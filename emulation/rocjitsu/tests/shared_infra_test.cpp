// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file shared_infra_test.cpp
/// @brief Phase B unit tests: addr_calc, MMA execution, wavefront context, CU factory.

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "mma_test_util.h"
#include "rocjitsu/isa/arch/amdgpu/cdna1/isa.h"
#include "rocjitsu/isa/arch/amdgpu/cdna2/isa.h"
#include "rocjitsu/isa/arch/amdgpu/cdna3/addr_calc.h"
#include "rocjitsu/isa/arch/amdgpu/cdna3/isa.h"
#include "rocjitsu/isa/arch/amdgpu/cdna4/addr_calc.h"
#include "rocjitsu/isa/arch/amdgpu/cdna4/isa.h"
#include "rocjitsu/isa/arch/amdgpu/cdna5/addr_calc.h"
#include "rocjitsu/isa/arch/amdgpu/cdna5/isa.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/vop1.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/vopc.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/vop1.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/vopc.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/vop1.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/vopc.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/vop1.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/vop2.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/vop3.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/vopc.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/vop1.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/vop2.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/vop3.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/vop3p.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/vopc.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/vop1.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/vop2.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/vopc.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/vop1.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/vopc.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/sopk.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/vop1.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/vop3.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/vop3p.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/vopc.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/vop1.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/vop3.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/vop3p.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/vopc.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/smem.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/vop1.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/vop2.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/vop3.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/vop3p.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/vopc.h"
#include "rocjitsu/isa/arch/amdgpu/generated/shared/isa_properties.h"
#include "rocjitsu/isa/arch/amdgpu/rdna1/isa.h"
#include "rocjitsu/isa/arch/amdgpu/rdna2/isa.h"
#include "rocjitsu/isa/arch/amdgpu/rdna3/addr_calc.h"
#include "rocjitsu/isa/arch/amdgpu/rdna3/isa.h"
#include "rocjitsu/isa/arch/amdgpu/rdna3_5/isa.h"
#include "rocjitsu/isa/arch/amdgpu/rdna4/addr_calc.h"
#include "rocjitsu/isa/arch/amdgpu/rdna4/isa.h"
#include "rocjitsu/isa/arch/amdgpu/shared/addr_calc_buffer.h"
#include "rocjitsu/isa/arch/amdgpu/shared/addr_calc_flat.h"
#include "rocjitsu/isa/arch/amdgpu/shared/addr_calc_scalar.h"
#include "rocjitsu/isa/arch/amdgpu/shared/alu_exceptions.h"
#include "rocjitsu/isa/arch/amdgpu/shared/dpp_sdwa_ops.h"
#include "rocjitsu/isa/arch/amdgpu/shared/ds_transpose.h"
#include "rocjitsu/isa/arch/amdgpu/shared/mma_exec.h"
#include "rocjitsu/isa/arch/amdgpu/shared/sdwa_disassembly.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/isa_traits.h"
#include "rocjitsu/kmd/linux/kfd_process.h"
#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l1_scalar_cache.h"
#include "rocjitsu/vm/amdgpu/l1_vector_cache.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include "legacy_gpu_memory_fixture.h"

#include "float_format_reference.h"
#include "simdojo/sim/simulation.h"
#include "util/bit.h"
#include "util/except.h"
#include "util/host_target.h"

#include <gtest/gtest.h>

#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {
constexpr uint32_t kRdnaFormat32 = 20u << 12; // V# word3 FORMAT = BUF_FMT_32_UINT

using namespace rocjitsu;

// ---------------------------------------------------------------------------
// Concept and trait verification (compile-time)
// ---------------------------------------------------------------------------

/*
 * \NPI new ISA family: add GpuIsa<<isa>::Isa> plus the relevant trait \
 * static_asserts (HasAccVgpr, HasMonolithicWaitcnt, ...) for it here.
 */
static_assert(GpuIsa<cdna3::Isa>);
static_assert(GpuIsa<cdna5::Isa>);
static_assert(GpuIsa<rdna4::Isa>);
static_assert(HasAccVgpr<cdna1::Isa>);
static_assert(HasAccVgpr<cdna2::Isa>);
static_assert(HasAccVgpr<cdna3::Isa>);
static_assert(HasAccVgpr<cdna4::Isa>);
static_assert(!HasAccVgpr<cdna5::Isa>);
static_assert(!HasAccVgpr<rdna4::Isa>);
static_assert(HasMonolithicWaitcnt<cdna3::Isa>);
static_assert(!HasMonolithicWaitcnt<cdna5::Isa>);
static_assert(!HasMonolithicWaitcnt<rdna4::Isa>);
static_assert(!isa_properties(rocjitsu::IsaFamily::Cdna3).supports_wgp_mode);
static_assert(isa_properties(rocjitsu::IsaFamily::Rdna4).supports_wgp_mode);
static_assert(!isa_properties(rocjitsu::IsaFamily::Cdna5).supports_wgp_mode);
static_assert(isa_properties(rocjitsu::IsaFamily::Cdna1).mode_has_gpr_idx_en);
static_assert(isa_properties(rocjitsu::IsaFamily::Cdna2).mode_has_gpr_idx_en);
static_assert(isa_properties(rocjitsu::IsaFamily::Cdna3).mode_has_gpr_idx_en);
static_assert(isa_properties(rocjitsu::IsaFamily::Cdna4).mode_has_gpr_idx_en);
static_assert(!isa_properties(rocjitsu::IsaFamily::Rdna1).mode_has_gpr_idx_en);
static_assert(!isa_properties(rocjitsu::IsaFamily::Rdna2).mode_has_gpr_idx_en);
static_assert(!isa_properties(rocjitsu::IsaFamily::Rdna3).mode_has_gpr_idx_en);
static_assert(!isa_properties(rocjitsu::IsaFamily::Rdna3_5).mode_has_gpr_idx_en);
static_assert(!isa_properties(rocjitsu::IsaFamily::Rdna4).mode_has_gpr_idx_en);
static_assert(!isa_properties(rocjitsu::IsaFamily::Cdna5).mode_has_gpr_idx_en);
static_assert(!isa_properties(rocjitsu::IsaFamily::Cdna3).uses_ttmp_workgroup_ids);
static_assert(isa_properties(rocjitsu::IsaFamily::Rdna4).uses_ttmp_workgroup_ids);
static_assert(!isa_properties(rocjitsu::IsaFamily::Rdna4).uses_cluster_ttmp_workgroup_ids);
static_assert(isa_properties(rocjitsu::IsaFamily::Cdna5).uses_ttmp_workgroup_ids);
static_assert(isa_properties(rocjitsu::IsaFamily::Cdna5).uses_cluster_ttmp_workgroup_ids);
static_assert(isa_properties(rocjitsu::IsaFamily::Cdna3).wave_state_layout ==
              WaveStateLayout::Legacy);
static_assert(isa_properties(rocjitsu::IsaFamily::Rdna4).wave_state_layout ==
              WaveStateLayout::Gfx12);
static_assert(isa_properties(rocjitsu::IsaFamily::Cdna5).wave_state_layout ==
              WaveStateLayout::Gfx12_5);
static_assert(isa_properties(rocjitsu::IsaFamily::Cdna3).compute_tmpring_wavesize_granule == 1024);
static_assert(isa_properties(rocjitsu::IsaFamily::Rdna3).compute_tmpring_wavesize_granule == 256);
static_assert(isa_properties(rocjitsu::IsaFamily::Rdna3).compute_tmpring_wavesize_bits == 15);
static_assert(isa_properties(rocjitsu::IsaFamily::Rdna4).compute_tmpring_wavesize_granule == 256);
static_assert(isa_properties(rocjitsu::IsaFamily::Rdna4).compute_tmpring_wavesize_bits == 18);
static_assert(isa_properties(rocjitsu::IsaFamily::Cdna5).compute_tmpring_wavesize_granule == 256);
static_assert(isa_properties(rocjitsu::IsaFamily::Cdna5).compute_tmpring_wavesize_bits == 18);
static_assert(isa_properties(rocjitsu::IsaFamily::Cdna2).descriptor_vgpr_count_granule_wave32 == 0);
static_assert(isa_properties(rocjitsu::IsaFamily::Cdna2).descriptor_vgpr_count_granule_wave64 == 8);
static_assert(isa_properties(rocjitsu::IsaFamily::Cdna3).descriptor_vgpr_count_granule_wave32 == 0);
static_assert(isa_properties(rocjitsu::IsaFamily::Cdna3).descriptor_vgpr_count_granule_wave64 == 8);
static_assert(isa_properties(rocjitsu::IsaFamily::Rdna4).descriptor_vgpr_count_granule_wave32 == 8);
static_assert(isa_properties(rocjitsu::IsaFamily::Rdna4).descriptor_vgpr_count_granule_wave64 == 4);
static_assert(isa_properties(rocjitsu::IsaFamily::Cdna5).descriptor_vgpr_count_granule_wave32 ==
              16);
static_assert(isa_properties(rocjitsu::IsaFamily::Cdna5).descriptor_vgpr_count_granule_wave64 == 0);

static_assert(isa_properties(rocjitsu::IsaFamily::Cdna4).vmcnt_capacity == 63);
static_assert(isa_properties(rocjitsu::IsaFamily::Cdna4).lgkmcnt_capacity == 15);
static_assert(isa_properties(rocjitsu::IsaFamily::Rdna3_5).vmcnt_capacity == 63);
static_assert(isa_properties(rocjitsu::IsaFamily::Rdna3_5).lgkmcnt_capacity == 63);
static_assert(isa_properties(rocjitsu::IsaFamily::Rdna4).vmcnt_capacity == 0);
static_assert(isa_properties(rocjitsu::IsaFamily::Rdna4).lgkmcnt_capacity == 0);

// RDNA3/3.5 retain monolithic S_WAITCNT (GFX11 layout).
static_assert(HasMonolithicWaitcnt<rdna3::Isa>);

// RDNA2 supports Wave64 (WF_SIZE_MAX inherited as 64).
static_assert(rdna2::Isa::WF_SIZE_MAX == 64);
static_assert(cdna5::Isa::WF_SIZE_MAX == 32);

// CDNA1-4 have 256 AccVGPRs; GFX1250 has none.
constexpr uint32_t kCdnaAccVgprsPerWf = cdna2::Isa::MAX_ACC_VGPRS_PER_WF;
static_assert(cdna1::Isa::MAX_ACC_VGPRS_PER_WF == kCdnaAccVgprsPerWf);
static_assert(kCdnaAccVgprsPerWf == 256);
static_assert(cdna3::Isa::MAX_ACC_VGPRS_PER_WF == kCdnaAccVgprsPerWf);
static_assert(cdna4::Isa::MAX_ACC_VGPRS_PER_WF == kCdnaAccVgprsPerWf);
static_assert(cdna5::Isa::MAX_ACC_VGPRS_PER_WF == 0);

TEST(IsaPropertiesTest, DescriptorVgprGranuleSupportsEveryAmdgpuWavefrontMode) {
  struct ExpectedGranule {
    rocjitsu::IsaFamily arch;
    uint32_t wavefront_size;
    uint32_t granule;
  };
  constexpr std::array cases = {
      ExpectedGranule{rocjitsu::IsaFamily::Cdna1, 64, 4},
      ExpectedGranule{rocjitsu::IsaFamily::Cdna2, 64, 8},
      ExpectedGranule{rocjitsu::IsaFamily::Cdna3, 64, 8},
      ExpectedGranule{rocjitsu::IsaFamily::Cdna4, 64, 8},
      ExpectedGranule{rocjitsu::IsaFamily::Rdna1, 32, 8},
      ExpectedGranule{rocjitsu::IsaFamily::Rdna1, 64, 4},
      ExpectedGranule{rocjitsu::IsaFamily::Rdna2, 32, 8},
      ExpectedGranule{rocjitsu::IsaFamily::Rdna2, 64, 4},
      ExpectedGranule{rocjitsu::IsaFamily::Rdna3, 32, 8},
      ExpectedGranule{rocjitsu::IsaFamily::Rdna3, 64, 4},
      ExpectedGranule{rocjitsu::IsaFamily::Rdna3_5, 32, 8},
      ExpectedGranule{rocjitsu::IsaFamily::Rdna3_5, 64, 4},
      ExpectedGranule{rocjitsu::IsaFamily::Rdna4, 32, 8},
      ExpectedGranule{rocjitsu::IsaFamily::Rdna4, 64, 4},
      ExpectedGranule{rocjitsu::IsaFamily::Cdna5, 32, 16},
  };

  for (const auto &[arch, wavefront_size, granule] : cases) {
    const auto actual = descriptor_vgpr_count_granule_for_wavefront(arch, wavefront_size);
    ASSERT_TRUE(actual.has_value());
    EXPECT_EQ(*actual, granule);
  }
}

TEST(IsaPropertiesTest, DescriptorVgprGranuleRejectsUnsupportedInputs) {
  EXPECT_FALSE(
      descriptor_vgpr_count_granule_for_wavefront(rocjitsu::IsaFamily::Rv32i, 32).has_value());
  EXPECT_FALSE(
      descriptor_vgpr_count_granule_for_wavefront(rocjitsu::IsaFamily::Rv64i, 64).has_value());
  EXPECT_FALSE(
      descriptor_vgpr_count_granule_for_wavefront(rocjitsu::IsaFamily::Cdna2, 32).has_value());
  EXPECT_FALSE(
      descriptor_vgpr_count_granule_for_wavefront(rocjitsu::IsaFamily::Cdna5, 64).has_value());
}

class Rdna3MemoryTestCu
    : public amdgpu::IsaExecComputeUnit<simdojo::ExecMode::FUNCTIONAL, rdna3::Isa> {
public:
  using Base = amdgpu::IsaExecComputeUnit<simdojo::ExecMode::FUNCTIONAL, rdna3::Isa>;

  Rdna3MemoryTestCu(std::string name, const amdgpu::ComputeUnitCore::Config &config,
                    amdgpu::GpuMemory *memory, amdgpu::L2Cache *l2)
      : Base(std::move(name), config, memory, l2) {
    if (l2) {
      l2->set_backing_memory(memory);
    }
    set_memory(memory);
    set_l2(l2);
  }

  void execute_and_route(Instruction *inst, amdgpu::Wavefront &wf) {
    std::unique_ptr<Instruction> owner(inst);
    EXPECT_TRUE(execute_instruction(inst, wf).succeeded());
    if (inst->is_memory_op()) {
      route_memory_inst(owner, wf);
    }
  }
};

TEST(RdnaWaitcntTest, Rdna3NamedSopkWaitcntsSetFineGrainedTargets) {
  amdgpu::GpuMemory mem("rdna3_waitcnt_mem");
  amdgpu::L2Cache l2("rdna3_waitcnt_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna3;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create("rdna3_waitcnt_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto dispatch = [&]() -> amdgpu::Wavefront * {
    // Recycle the single scratch slot: terminate a resident wave (freeing it) so
    // the next dispatch has a free slot, mirroring s_endpgm on real hardware.
    if (cu->wf(0) && !cu->wf(0)->is_halted()) {
      cu->wf(0)->halt();
    }
    auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
    EXPECT_NE(wf, nullptr);
    return wf;
  };

  {
    auto *wf = dispatch();
    ASSERT_NE(wf, nullptr);
    wf->wait_counters().increment(amdgpu::WaitCounterType::STORECNT);
    const std::array<rdna3::MachineInst, 2> words = {0xBC000000u, 0x00000000u};
    rdna3::SWaitcntVscntSopk inst(words.data());

    inst.execute_impl(*wf);
    EXPECT_EQ(wf->wait_target().vscnt, 0);
    EXPECT_EQ(wf->state(), amdgpu::WfState::WAITCNT);
  }

  {
    auto *wf = dispatch();
    ASSERT_NE(wf, nullptr);
    wf->wait_counters().increment(amdgpu::WaitCounterType::LOADCNT);
    const std::array<rdna3::MachineInst, 2> words = {0xBC800000u, 0x00000000u};
    rdna3::SWaitcntVmcntSopk inst(words.data());

    inst.execute_impl(*wf);
    EXPECT_EQ(wf->wait_target().vmcnt, 0);
    EXPECT_EQ(wf->state(), amdgpu::WfState::WAITCNT);
  }

  {
    auto *wf = dispatch();
    ASSERT_NE(wf, nullptr);
    wf->wait_counters().increment(amdgpu::WaitCounterType::EXPCNT);
    const std::array<rdna3::MachineInst, 2> words = {0xBD000000u, 0x00000000u};
    rdna3::SWaitcntExpcntSopk inst(words.data());

    inst.execute_impl(*wf);
    EXPECT_EQ(wf->wait_target().expcnt, 0);
    EXPECT_EQ(wf->state(), amdgpu::WfState::WAITCNT);
  }

  {
    auto *wf = dispatch();
    ASSERT_NE(wf, nullptr);
    wf->wait_counters().increment(amdgpu::WaitCounterType::DSCNT);
    const std::array<rdna3::MachineInst, 2> words = {0xBD800000u, 0x00000000u};
    rdna3::SWaitcntLgkmcntSopk inst(words.data());

    inst.execute_impl(*wf);
    EXPECT_EQ(wf->wait_target().lgkmcnt, 0);
    EXPECT_EQ(wf->state(), amdgpu::WfState::WAITCNT);
  }
}

TEST(UtilBitTest, IsAlignedChecksPowerOfTwoAlignment) {
  EXPECT_TRUE(util::is_aligned<uint64_t>(0x1000u, 4u));
  EXPECT_TRUE(util::is_aligned<uint32_t>(0u, 8u));
  EXPECT_FALSE(util::is_aligned<uint64_t>(0x1003u, 4u));
}

// ---------------------------------------------------------------------------
// MFMA register layout tests
// ---------------------------------------------------------------------------

TEST(MfmaExecTest, InputLocF16_4x4x4) {
  // v_mfma_f32_4x4x4f16:
  // lanes_per_block = 64 / (4 * 4) = 4, elems_per_group = 4/4 = 1.
  auto loc = amdgpu::input_loc(4, 4, 4, /*i=*/2, /*k=*/0, /*b=*/0, 32);
  EXPECT_EQ(loc.vgpr_offset, 0u);
  EXPECT_EQ(loc.lane, 2u); // b*dim + ... = 0*4 + (0/1)*4*4 + 2 = 2
  EXPECT_EQ(loc.sub_element, 0u);
}

TEST(MfmaExecTest, InputLocF16_16x16) {
  // 16x16x16 with 1 block, f16 inputs: each lane holds 16 * 2B = 32B = 8 dwords.
  // lanes_per_block = 64 / (16 * 1) = 4
  // elems_per_group = 16 / 4 = 4
  // For i=0, k=0, b=0: local=0%4=0, lane=0*16+0*16*1+0=0, per_dword=2
  // vgpr_offset = 0/2 = 0, sub_element = 0%2 = 0
  auto loc = amdgpu::input_loc(16, 16, 1, 0, 0, 0, 16);
  EXPECT_EQ(loc.vgpr_offset, 0u);
  EXPECT_EQ(loc.lane, 0u);
  EXPECT_EQ(loc.sub_element, 0u);

  // k=1: local=1, vgpr_offset = 1/2 = 0, sub_element = 1
  auto loc1 = amdgpu::input_loc(16, 16, 1, 0, 1, 0, 16);
  EXPECT_EQ(loc1.vgpr_offset, 0u);
  EXPECT_EQ(loc1.sub_element, 1u);
}

TEST(MfmaExecTest, Gfx11WmmaIu8InputLocReplicatesKAcrossHalfwaves) {
  auto g0k0 = amdgpu::gfx11_wmma_input_loc<16, 16>(/*i=*/3, /*k=*/0, 8,
                                                   /*lane_group=*/0);
  EXPECT_EQ(g0k0.vgpr_offset, 0u);
  EXPECT_EQ(g0k0.lane, 3u);
  EXPECT_EQ(g0k0.sub_element, 0u);

  auto g0k15 = amdgpu::gfx11_wmma_input_loc<16, 16>(/*i=*/3, /*k=*/15, 8,
                                                    /*lane_group=*/0);
  EXPECT_EQ(g0k15.vgpr_offset, 3u);
  EXPECT_EQ(g0k15.lane, 3u);
  EXPECT_EQ(g0k15.sub_element, 3u);

  auto g1k15 = amdgpu::gfx11_wmma_input_loc<16, 16>(/*i=*/3, /*k=*/15, 8,
                                                    /*lane_group=*/1);
  EXPECT_EQ(g1k15.vgpr_offset, 3u);
  EXPECT_EQ(g1k15.lane, 19u);
  EXPECT_EQ(g1k15.sub_element, 3u);
}

TEST(MfmaExecTest, Gfx1250WmmaIu8K64PreservesSixteenElementKBlocks) {
  struct Anchor {
    uint32_t k;
    uint32_t lane;
    uint32_t slot;
  };
  constexpr std::array anchors{
      Anchor{0, 3, 0},   Anchor{15, 3, 15}, Anchor{16, 19, 0},  Anchor{31, 19, 15},
      Anchor{32, 3, 16}, Anchor{47, 3, 31}, Anchor{48, 19, 16}, Anchor{63, 19, 31},
  };
  for (const auto &anchor : anchors) {
    const auto loc = amdgpu::wmma_input_loc<16, 64>(/*i=*/3, anchor.k, 8);
    EXPECT_EQ(loc.lane, anchor.lane) << anchor.k;
    EXPECT_EQ(loc.vgpr_offset, anchor.slot / 4) << anchor.k;
    EXPECT_EQ(loc.sub_element, anchor.slot % 4) << anchor.k;
  }
}

TEST(MfmaExecTest, Gfx11WmmaOutputLoc32PairsRowsAcrossHalfwaves) {
  auto r0 = amdgpu::gfx11_wmma_output_loc_32<16, 16>(amdgpu::WMMA_WAVE32, /*row=*/0, /*col=*/5);
  EXPECT_EQ(r0.reg, 0u);
  EXPECT_EQ(r0.lane, 5u);

  auto r1 = amdgpu::gfx11_wmma_output_loc_32<16, 16>(amdgpu::WMMA_WAVE32, /*row=*/1, /*col=*/5);
  EXPECT_EQ(r1.reg, 0u);
  EXPECT_EQ(r1.lane, 21u);

  auto r2 = amdgpu::gfx11_wmma_output_loc_32<16, 16>(amdgpu::WMMA_WAVE32, /*row=*/2, /*col=*/5);
  EXPECT_EQ(r2.reg, 1u);
  EXPECT_EQ(r2.lane, 5u);

  auto r15 = amdgpu::gfx11_wmma_output_loc_32<16, 16>(amdgpu::WMMA_WAVE32, /*row=*/15, /*col=*/5);
  EXPECT_EQ(r15.reg, 7u);
  EXPECT_EQ(r15.lane, 21u);
}

TEST(MfmaExecTest, Gfx11WmmaOutputLoc32UsesFourLaneGroupsForWave64) {
  auto r0 = amdgpu::gfx11_wmma_output_loc_32<16, 16>(amdgpu::WMMA_WAVE64, /*row=*/0, /*col=*/5);
  EXPECT_EQ(r0.reg, 0u);
  EXPECT_EQ(r0.lane, 5u);

  auto r1 = amdgpu::gfx11_wmma_output_loc_32<16, 16>(amdgpu::WMMA_WAVE64, /*row=*/1, /*col=*/5);
  EXPECT_EQ(r1.reg, 0u);
  EXPECT_EQ(r1.lane, 21u);

  auto r2 = amdgpu::gfx11_wmma_output_loc_32<16, 16>(amdgpu::WMMA_WAVE64, /*row=*/2, /*col=*/5);
  EXPECT_EQ(r2.reg, 0u);
  EXPECT_EQ(r2.lane, 37u);

  auto r3 = amdgpu::gfx11_wmma_output_loc_32<16, 16>(amdgpu::WMMA_WAVE64, /*row=*/3, /*col=*/5);
  EXPECT_EQ(r3.reg, 0u);
  EXPECT_EQ(r3.lane, 53u);

  auto r15 = amdgpu::gfx11_wmma_output_loc_32<16, 16>(amdgpu::WMMA_WAVE64, /*row=*/15, /*col=*/5);
  EXPECT_EQ(r15.reg, 3u);
  EXPECT_EQ(r15.lane, 53u);
}

TEST(MfmaExecTest, SwmmacK32InputLocUsesSparseHardwareLayout) {
  // RDNA4 K=32 SWMMAC is not the dense WMMA K=16/K=32 register layout.
  // These positions match the gfx12 builtin layout used by the silicon tests.
  auto a_h_g2s0 = amdgpu::swmmac_a_input_loc<16, 32>(/*row=*/3, /*compressed_k=*/4, 16);
  EXPECT_EQ(a_h_g2s0.lane, 19u);
  EXPECT_EQ(a_h_g2s0.vgpr_offset, 0u);
  EXPECT_EQ(a_h_g2s0.sub_element, 0u);

  auto a_h_g4s1 = amdgpu::swmmac_a_input_loc<16, 32>(/*row=*/3, /*compressed_k=*/9, 16);
  EXPECT_EQ(a_h_g4s1.lane, 3u);
  EXPECT_EQ(a_h_g4s1.vgpr_offset, 2u);
  EXPECT_EQ(a_h_g4s1.sub_element, 1u);

  auto b_h_k10 = amdgpu::swmmac_b_input_loc<16, 32>(/*col=*/5, /*dense_k=*/10, 16);
  EXPECT_EQ(b_h_k10.lane, 21u);
  EXPECT_EQ(b_h_k10.vgpr_offset, 1u);
  EXPECT_EQ(b_h_k10.sub_element, 0u);

  auto a_fp8_g4s1 = amdgpu::swmmac_a_input_loc<16, 32>(/*row=*/3, /*compressed_k=*/9, 8);
  EXPECT_EQ(a_fp8_g4s1.lane, 19u);
  EXPECT_EQ(a_fp8_g4s1.vgpr_offset, 0u);
  EXPECT_EQ(a_fp8_g4s1.sub_element, 1u);

  auto b_fp8_k10 = amdgpu::swmmac_b_input_loc<16, 32>(/*col=*/5, /*dense_k=*/10, 8);
  EXPECT_EQ(b_fp8_k10.lane, 5u);
  EXPECT_EQ(b_fp8_k10.vgpr_offset, 2u);
  EXPECT_EQ(b_fp8_k10.sub_element, 2u);

  auto h_idx_g2s0 = amdgpu::swmmac_index_loc<16, 32>(16, /*row=*/3, /*compressed_k=*/4, 16);
  EXPECT_EQ(h_idx_g2s0.lane, 19u);
  EXPECT_EQ(h_idx_g2s0.local_compressed_k, 0u);

  auto fp8_idx_g4s0 = amdgpu::swmmac_index_loc<16, 32>(8, /*row=*/3, /*compressed_k=*/8, 16);
  EXPECT_EQ(fp8_idx_g4s0.lane, 19u);
  EXPECT_EQ(fp8_idx_g4s0.local_compressed_k, 0u);
}

TEST(MfmaExecTest, Gfx1250SwmmacK128Iu8LocationsMatchHardwareReferenceKernels) {
  // These anchors record the layout required by hardware-reference Tensile
  // kernels. They intentionally do not claim agreement with the public CDNA5
  // sparse-layout text, which describes different B and selector routing.
  for (uint32_t ck = 0; ck < 64; ++ck) {
    const uint32_t expected_a_lane = 5u + 16u * ((ck >> 4) & 1u);
    const uint32_t expected_a_slot = (ck & 15u) + 16u * (ck >> 5);
    const auto a = amdgpu::swmmac_a_input_loc<16, 128>(/*row=*/5, ck, 8);
    EXPECT_EQ(a.lane, expected_a_lane) << ck;
    EXPECT_EQ(a.vgpr_offset, expected_a_slot / 4) << ck;
    EXPECT_EQ(a.sub_element, expected_a_slot % 4) << ck;

    const auto index = amdgpu::swmmac_index_loc<16, 128>(8, /*row=*/5, ck, /*index_entries=*/32);
    EXPECT_EQ(index.lane, 5u + 16u * (ck / 32u)) << ck;
    EXPECT_EQ(index.local_compressed_k, ck % 32u) << ck;
  }

  for (uint32_t k = 0; k < 128; ++k) {
    const uint32_t expected_lane = 7u + 16u * ((k >> 5) & 1u);
    const uint32_t expected_slot = (k & 31u) + 32u * (k >> 6);
    const auto b = amdgpu::swmmac_b_input_loc<16, 128>(/*col=*/7, k, 8);
    EXPECT_EQ(b.lane, expected_lane) << k;
    EXPECT_EQ(b.vgpr_offset, expected_slot / 4) << k;
    EXPECT_EQ(b.sub_element, expected_slot % 4) << k;
  }
}

TEST(TransposeLoadTest, WmmaTrB8Wave32MatchesMatrixLayout) {
  amdgpu::VectorMemState state(amdgpu::GLOBAL_MEM);
  state.wf_size = 32;
  state.num_elems = 2;
  state.transpose = static_cast<uint8_t>(amdgpu::TransposeKind::WMMA_TR_B8);
  state.response_data.resize(32 * 8);
  for (uint32_t source_lane = 0; source_lane < 32; ++source_lane) {
    for (uint32_t byte = 0; byte < 8; ++byte) {
      state.response_data[source_lane * 8 + byte] = static_cast<uint8_t>(source_lane * 8 + byte);
    }
  }

  amdgpu::transpose_response(state);

  ASSERT_EQ(state.num_elems, 2u);
  ASSERT_EQ(state.response_data.size(), 32u * 8u);
  for (uint32_t source_lane = 0; source_lane < 32; ++source_lane) {
    const uint32_t k = (source_lane & 7u) + 8u * (source_lane >> 4);
    for (uint32_t byte = 0; byte < 8; ++byte) {
      const uint32_t row = byte + 8u * ((source_lane >> 3) & 1u);
      const uint32_t lane = row + 16u * ((k >> 3) & 1u);
      const uint32_t slot = (k & 3u) + 4u * ((k >> 2) & 1u);
      EXPECT_EQ(state.response_data[lane * 8 + slot], static_cast<uint8_t>(source_lane * 8 + byte));
    }
  }
}

TEST(TransposeLoadTest, WmmaTrB8Wave64UsesFirst32AddressesAndOneVgpr) {
  amdgpu::VectorMemState state(amdgpu::GLOBAL_MEM);
  state.wf_size = 64;
  state.num_elems = 2;
  state.lane_mask = ~0ULL;
  state.transpose = static_cast<uint8_t>(amdgpu::TransposeKind::WMMA_TR_B8);
  state.response_data.assign(64 * 8, 0xEE);
  for (uint32_t source_lane = 0; source_lane < 32; ++source_lane) {
    for (uint32_t byte = 0; byte < 8; ++byte) {
      state.response_data[source_lane * 8 + byte] = static_cast<uint8_t>(source_lane * 8 + byte);
    }
  }

  EXPECT_EQ(amdgpu::transpose_request_lane_mask(state, state.wf_size), 0xFFFF'FFFFULL);
  amdgpu::transpose_response(state);

  ASSERT_EQ(state.num_elems, 1u);
  ASSERT_EQ(state.response_data.size(), 64u * 4u);
  for (uint32_t source_lane = 0; source_lane < 32; ++source_lane) {
    const uint32_t k = (source_lane & 7u) + 8u * (source_lane >> 4);
    for (uint32_t byte = 0; byte < 8; ++byte) {
      const uint32_t row = byte + 8u * ((source_lane >> 3) & 1u);
      const uint32_t lane = row + 16u * ((k >> 3) & 1u) + 32u * ((k >> 2) & 1u);
      EXPECT_EQ(state.response_data[lane * 4 + (k & 3u)],
                static_cast<uint8_t>(source_lane * 8 + byte));
    }
  }
}

TEST(TransposeLoadTest, Cdna4B64TrB8MatchesMfmaLaneLayout) {
  amdgpu::VectorMemState state(amdgpu::LOCAL_MEM);
  state.wf_size = 64;
  state.num_elems = 2;
  state.lane_mask = ~0ULL;
  state.transpose = static_cast<uint8_t>(amdgpu::TransposeKind::B64_TR_B8);
  state.response_data.resize(64 * 8);
  for (uint32_t source_lane = 0; source_lane < 64; ++source_lane) {
    for (uint32_t byte = 0; byte < 8; ++byte) {
      state.response_data[source_lane * 8 + byte] = static_cast<uint8_t>(source_lane * 8 + byte);
    }
  }

  const auto input = state.response_data;
  const auto *storage = state.response_data.data();
  amdgpu::transpose_response(state);

  EXPECT_EQ(storage, state.response_data.data());
  ASSERT_EQ(state.num_elems, 2u);
  for (uint32_t dest_lane = 0; dest_lane < 64; ++dest_lane) {
    const uint32_t source_byte = dest_lane & 7u;
    const uint32_t source_base = (dest_lane & ~0xfu) | ((dest_lane >> 3) & 1u);
    for (uint32_t dest_byte = 0; dest_byte < 8; ++dest_byte) {
      EXPECT_EQ(state.response_data[dest_lane * 8 + dest_byte],
                input[(source_base + 2 * dest_byte) * 8 + source_byte]);
    }
  }
}

TEST(TransposeLoadTest, Cdna4B64TrB16MatchesMfmaLaneLayout) {
  for (unsigned lanes : {32u, 64u}) {
    amdgpu::VectorMemState state(amdgpu::LOCAL_MEM);
    state.wf_size = lanes;
    state.num_elems = 2;
    state.transpose = static_cast<uint8_t>(amdgpu::TransposeKind::B64_TR_B16);
    state.response_data.resize(lanes * 8);
    for (unsigned i = 0; i < lanes * 4; ++i) {
      state.response_data[2 * i] = static_cast<uint8_t>(i);
      state.response_data[2 * i + 1] = static_cast<uint8_t>(i ^ 0xa5);
    }
    const auto input = state.response_data;
    const auto *storage = state.response_data.data();
    amdgpu::transpose_response(state);
    EXPECT_EQ(storage, state.response_data.data());
    for (unsigned lane = 0; lane < lanes; ++lane) {
      for (unsigned n = 0; n < 4; ++n) {
        const unsigned src_lane = (lane & ~15u) | (n << 2) | ((lane >> 2) & 3);
        const unsigned src = src_lane * 8 + (lane & 3) * 2;
        const unsigned dst = lane * 8 + n * 2;
        EXPECT_EQ(state.response_data[dst], input[src]);
        EXPECT_EQ(state.response_data[dst + 1], input[src + 1]);
      }
    }
  }
}

TEST(TransposeLoadTest, Cdna4ShortB64ResponsesZeroMissingElements) {
  amdgpu::VectorMemState state(amdgpu::LOCAL_MEM);
  state.wf_size = 64;
  state.num_elems = 2;
  for (auto kind : {amdgpu::TransposeKind::B64_TR_B8, amdgpu::TransposeKind::B64_TR_B16}) {
    state.transpose = static_cast<uint8_t>(kind);
    // One full group followed by two byte rows (one halfword row) and a byte.
    state.response_data.assign(161, 0xaa);
    amdgpu::transpose_response(state);
    std::vector<uint8_t> expected(161, 0);
    std::fill_n(expected.begin(), 128, 0xaa);
    for (unsigned lane = 0; lane < 4; ++lane) {
      expected[128 + 8 * lane] = 0xaa;
      expected[129 + 8 * lane] = 0xaa;
    }
    if (kind == amdgpu::TransposeKind::B64_TR_B8) {
      expected[130] = 0xaa; // Source byte 160 is present.
      expected[160] = 0xaa; // The final destination is a complete byte.
    }
    // For B16, bytes 130-131 need the incomplete source at 160. Byte 160
    // itself also lacks a complete destination halfword.
    EXPECT_EQ(state.response_data, expected);
  }
}

// Layouts independently described by Triton TargetFeatures (CDNA4 B4) and
// ROCm FlyDSL CDNA4 CopyAtom (B4/B6). Exercise every bit, including packed
// six-bit fields that cross DWORDs and both wave halves.
TEST(TransposeLoadTest, Cdna4SubbyteTransposesEveryBitWithinSixteenLaneMatrices) {
  for (unsigned bits : {4u, 6u}) {
    const unsigned lane_bytes = bits * 2;
    amdgpu::VectorMemState state(amdgpu::LOCAL_MEM);
    state.wf_size = 64;
    state.num_elems = lane_bytes / 4;
    state.transpose = static_cast<uint8_t>(bits == 4 ? amdgpu::TransposeKind::CDNA4_TR_B4
                                                     : amdgpu::TransposeKind::CDNA4_TR_B6);
    for (unsigned input_bit = 0; input_bit < 64 * lane_bytes * 8; ++input_bit) {
      state.response_data.assign(64 * lane_bytes, 0);
      state.response_data[input_bit / 8] = 1u << (input_bit % 8);
      const unsigned source_lane = input_bit / (16 * bits);
      const unsigned source_element = (input_bit / bits) % 16;
      const unsigned output_bit =
          ((source_lane / 16 * 16 + source_element) * 16 + source_lane % 16) * bits +
          input_bit % bits;
      std::vector<uint8_t> expected(64 * lane_bytes, 0);
      expected[output_bit / 8] = 1u << (output_bit % 8);
      amdgpu::transpose_response(state);
      EXPECT_EQ(state.response_data, expected) << "bits=" << bits << " input_bit=" << input_bit;
    }
  }
}

// Preserve the CDNA5 register/lane bit basis when adding the CDNA4 routing.
TEST(TransposeLoadTest, Cdna5SubbyteTransposesEveryBitAcrossInterleavedGroups) {
  for (uint32_t bits : {4u, 6u}) {
    const uint32_t lane_bytes = bits * 2;
    amdgpu::VectorMemState state(amdgpu::LOCAL_MEM);
    state.wf_size = 64;
    state.num_elems = lane_bytes / 4;
    state.transpose = static_cast<uint8_t>(bits == 4 ? amdgpu::TransposeKind::TR_B4
                                                     : amdgpu::TransposeKind::TR_B6);
    for (uint32_t input_bit = 0; input_bit < 64 * lane_bytes * 8; ++input_bit) {
      state.response_data.assign(64 * lane_bytes, 0);
      state.response_data[input_bit / 8] = 1u << (input_bit % 8);
      const uint32_t source_lane = input_bit / (16 * bits);
      const uint32_t source_element = (input_bit / bits) % 16;
      const uint32_t matrix_lane_bit = bits == 4 ? 3 : 2;
      const uint32_t dest_lane =
          (source_lane & 32) | (((source_lane >> matrix_lane_bit) & 1) << 4) | source_element;
      // Remove the lane bit selecting the other sixteen-lane matrix.
      const uint32_t low_mask = (1u << matrix_lane_bit) - 1;
      const uint32_t dest_element =
          (source_lane & low_mask) |
          (((source_lane & 31) >> (matrix_lane_bit + 1)) << matrix_lane_bit);
      const uint32_t output_bit = (dest_lane * 16 + dest_element) * bits + input_bit % bits;
      std::vector<uint8_t> expected(64 * lane_bytes, 0);
      expected[output_bit / 8] = 1u << (output_bit % 8);
      amdgpu::transpose_response(state);
      EXPECT_EQ(state.response_data, expected) << "bits=" << bits << " input_bit=" << input_bit;
    }
  }
}

TEST(TransposeLoadTest, Cdna5DsTrB8MatchesMatrixLayout) {
  amdgpu::VectorMemState state(amdgpu::LOCAL_MEM);
  state.wf_size = 32;
  state.num_elems = 2;
  state.lane_mask = 0xFFFF'FFFFULL;
  state.transpose = static_cast<uint8_t>(amdgpu::TransposeKind::CDNA5_DS_TR_B8);
  state.response_data.resize(32 * 8);
  for (uint32_t source_lane = 0; source_lane < 32; ++source_lane) {
    const uint32_t row =
        8u * (source_lane >> 4) + (source_lane & 3u) + 4u * ((source_lane >> 3) & 1u);
    const uint32_t col_base = 8u * ((source_lane >> 2) & 1u);
    for (uint32_t byte = 0; byte < 8; ++byte) {
      state.response_data[source_lane * 8 + byte] =
          static_cast<uint8_t>(row * 16 + col_base + byte);
    }
  }

  amdgpu::transpose_response(state);

  ASSERT_EQ(state.num_elems, 2u);
  for (uint32_t dest_lane = 0; dest_lane < 32; ++dest_lane) {
    const uint32_t row_base = 8u * (dest_lane >> 4);
    const uint32_t col = dest_lane & 15u;
    for (uint32_t byte = 0; byte < 8; ++byte) {
      EXPECT_EQ(state.response_data[dest_lane * 8 + byte],
                static_cast<uint8_t>((row_base + byte) * 16 + col));
    }
  }
}

TEST(MfmaExecTest, Gfx12Wave64WmmaLocSplitsKAcrossFourLaneGroups) {
  auto a_k8 = amdgpu::gfx12_wmma_input_loc<16, 16>(amdgpu::WMMA_WAVE64, /*i=*/3, /*k=*/8, 16);
  EXPECT_EQ(a_k8.lane, 35u);
  EXPECT_EQ(a_k8.vgpr_offset, 0u);
  EXPECT_EQ(a_k8.sub_element, 0u);

  auto a_k15 = amdgpu::gfx12_wmma_input_loc<16, 16>(amdgpu::WMMA_WAVE64, /*i=*/3, /*k=*/15, 8);
  EXPECT_EQ(a_k15.lane, 51u);
  EXPECT_EQ(a_k15.vgpr_offset, 0u);
  EXPECT_EQ(a_k15.sub_element, 3u);

  auto out32 = amdgpu::gfx12_wmma_output_loc_32<16, 16>(amdgpu::WMMA_WAVE64, /*row=*/13, /*col=*/5);
  EXPECT_EQ(out32.lane, 53u);
  EXPECT_EQ(out32.reg, 1u);

  auto out16 = amdgpu::gfx12_wmma_output_loc_16<16, 16>(amdgpu::WMMA_WAVE64, /*row=*/13, /*col=*/5);
  EXPECT_EQ(out16.lane, 53u);
  EXPECT_EQ(out16.reg, 0u);
  EXPECT_EQ(out16.sub_element, 1u);
}

TEST(MfmaExecTest, Gfx12Wave64SwmmacK32LocUsesSparseHardwareLayout) {
  auto a_h_g4s1 =
      amdgpu::swmmac_a_input_loc<16, 32>(amdgpu::WMMA_WAVE64, /*row=*/3, /*compressed_k=*/9, 16);
  EXPECT_EQ(a_h_g4s1.lane, 35u);
  EXPECT_EQ(a_h_g4s1.vgpr_offset, 0u);
  EXPECT_EQ(a_h_g4s1.sub_element, 1u);

  auto b_h_k20 =
      amdgpu::swmmac_b_input_loc<16, 32>(amdgpu::WMMA_WAVE64, /*col=*/5, /*dense_k=*/20, 16);
  EXPECT_EQ(b_h_k20.lane, 37u);
  EXPECT_EQ(b_h_k20.vgpr_offset, 2u);
  EXPECT_EQ(b_h_k20.sub_element, 0u);

  auto a_fp8_g2s0 =
      amdgpu::swmmac_a_input_loc<16, 32>(amdgpu::WMMA_WAVE64, /*row=*/3, /*compressed_k=*/4, 8);
  EXPECT_EQ(a_fp8_g2s0.lane, 35u);
  EXPECT_EQ(a_fp8_g2s0.vgpr_offset, 0u);
  EXPECT_EQ(a_fp8_g2s0.sub_element, 0u);

  auto b_fp8_k10 =
      amdgpu::swmmac_b_input_loc<16, 32>(amdgpu::WMMA_WAVE64, /*col=*/5, /*dense_k=*/10, 8);
  EXPECT_EQ(b_fp8_k10.lane, 37u);
  EXPECT_EQ(b_fp8_k10.vgpr_offset, 0u);
  EXPECT_EQ(b_fp8_k10.sub_element, 2u);

  auto h_idx_g4s1 = amdgpu::swmmac_index_loc<16, 32>(amdgpu::WMMA_WAVE64, 16, /*row=*/3,
                                                     /*compressed_k=*/9, 16);
  EXPECT_EQ(h_idx_g4s1.lane, 35u);
  EXPECT_EQ(h_idx_g4s1.local_compressed_k, 1u);

  auto fp8_idx_g2s0 = amdgpu::swmmac_index_loc<16, 32>(amdgpu::WMMA_WAVE64, 8, /*row=*/3,
                                                       /*compressed_k=*/4, 16);
  EXPECT_EQ(fp8_idx_g2s0.lane, 35u);
  EXPECT_EQ(fp8_idx_g2s0.local_compressed_k, 0u);
}

TEST(MfmaExecTest, Cdna3CvtFp8Bf8UsesFnuzEncoding) {
  ScopedIsaExecutionBackend execution_backend_scope{&cdna3::execution_backend()};
  amdgpu::GpuMemory mem("cdna3_cvt_fnuz_mem");
  amdgpu::L2Cache l2("cdna3_cvt_fnuz_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna3;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 104;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create("cdna3_cvt_fnuz_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 64u);
  wf->set_exec(~0ULL);

  constexpr uint32_t kSrc = 4;
  constexpr uint32_t kDstFp8 = 8;
  constexpr uint32_t kDstBf8 = 9;
  uint32_t vbase = wf->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    uint8_t byte = (lane & 1u) ? 0xC0u : 0x40u;
    cu->write_vgpr(vbase + kSrc, lane, byte);
  }

  cdna3::Vop1MachineInst raw_fp8{};
  raw_fp8.src0 = 256 + kSrc;
  raw_fp8.vdst = kDstFp8;
  cdna3::VCvtF32Fp8Vop1 cvt_fp8(reinterpret_cast<const cdna3::MachineInst *>(&raw_fp8));
  cvt_fp8.execute_impl(*wf);

  cdna3::Vop1MachineInst raw_bf8{};
  raw_bf8.src0 = 256 + kSrc;
  raw_bf8.vdst = kDstBf8;
  cdna3::VCvtF32Bf8Vop1 cvt_bf8(reinterpret_cast<const cdna3::MachineInst *>(&raw_bf8));
  cvt_bf8.execute_impl(*wf);

  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    // FNUZ encodes +1 and -1 as 0x40 and 0xc0 in both formats.
    const float expected = (lane & 1u) ? -1.0f : 1.0f;
    float cvt_fp8_value = std::bit_cast<float>(cu->read_vgpr(vbase + kDstFp8, lane));
    EXPECT_EQ(cvt_fp8_value, expected) << "fp8 lane=" << lane;

    float cvt_bf8_value = std::bit_cast<float>(cu->read_vgpr(vbase + kDstBf8, lane));
    EXPECT_EQ(cvt_bf8_value, expected) << "bf8 lane=" << lane;
  }
}

void write_packed_byte(amdgpu::ComputeUnitCore &cu, uint32_t reg, uint32_t lane, uint32_t byte,
                       uint8_t value) {
  const uint32_t shift = 8u * byte;
  const uint32_t old = cu.read_vgpr(reg, lane);
  cu.write_vgpr(reg, lane, (old & ~(0xFFu << shift)) | (static_cast<uint32_t>(value) << shift));
}

void fill_vgprs(amdgpu::ComputeUnitCore &cu, uint32_t base, uint32_t regs, uint32_t lanes,
                uint32_t value) {
  for (uint32_t reg = 0; reg < regs; ++reg) {
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      cu.write_vgpr(base + reg, lane, value);
    }
  }
}

TEST(MfmaExecTest, SwmmacI32K64U4VaryingSelectorsMatchSparseReference) {
  amdgpu::GpuMemory gpu_mem("rdna4_swmmac_u4_exec_mem");
  amdgpu::L2Cache l2("rdna4_swmmac_u4_exec_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 256;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("rdna4_swmmac_u4_exec", cfg, &gpu_mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 32u);
  wf->set_exec((1ULL << wf->wf_size()) - 1ULL);

  const uint32_t vb = wf->vgpr_alloc().base;
  const uint32_t a_base = vb, b_base = vb + 4;
  const uint32_t d_base = vb + 20, index_base = vb + 32;
  fill_vgprs(*cu, vb, 40, 32, 0);
  constexpr std::array<std::array<uint32_t, 2>, 6> pairs = {
      {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}}};
  auto write_nibble = [&](uint32_t base, const amdgpu::InputLoc &loc, uint32_t value) {
    const uint32_t reg = base + loc.vgpr_offset;
    const uint32_t shift = 4u * loc.sub_element;
    const uint32_t old = cu->read_vgpr(reg, loc.lane);
    cu->write_vgpr(reg, loc.lane, old | (value << shift));
  };

  for (uint32_t row = 0; row < 16; ++row) {
    for (uint32_t group = 0; group < 16; ++group) {
      const auto pair = pairs[(row + group + 73u) % pairs.size()];
      // K=64 selectors follow the same interleaved lane halves as sparse A.
      const uint32_t lane = row + 16u * ((group / 4u) & 1u);
      const uint32_t shift = 4u * (4u * (group / 8u) + group % 4u);
      const uint32_t old = cu->read_vgpr(index_base, lane);
      cu->write_vgpr(index_base, lane, old | ((pair[0] | (pair[1] << 2u)) << shift));
      for (uint32_t slot = 0; slot < 2; ++slot) {
        write_nibble(a_base, amdgpu::swmmac_a_input_loc<16, 64>(32, row, 2u * group + slot, 4), 1u);
      }
    }
  }
  for (uint32_t k = 0; k < 64; ++k) {
    for (uint32_t col = 0; col < 16; ++col) {
      write_nibble(b_base, amdgpu::swmmac_b_input_loc<16, 64>(32, col, k, 4), (k % 15u) + 1u);
    }
  }

  ASSERT_NO_FATAL_FAILURE(
      mma_test::execute(*cu, *wf,
                        rdna4::build_vop3p(rdna4::kVSwmmacI3216x16x64Iu4Vop3p,
                                           {.vdst = uint8_t(d_base - vb),
                                            .src0 = uint16_t(256 + a_base - vb),
                                            .src1 = uint16_t(256 + b_base - vb),
                                            .src2 = uint16_t(256 + index_base - vb)})));
  for (uint32_t row = 0; row < 16; ++row) {
    for (uint32_t col = 0; col < 16; ++col) {
      uint32_t expected = 0;
      for (uint32_t group = 0; group < 16; ++group) {
        const auto pair = pairs[(row + group + 73u) % pairs.size()];
        expected += ((4u * group + pair[0]) % 15u) + 1u;
        expected += ((4u * group + pair[1]) % 15u) + 1u;
      }
      const auto out = amdgpu::wmma_output_loc_32<16, 16>(row, col);
      EXPECT_EQ(cu->read_vgpr(d_base + out.reg, out.lane), expected) << row << "," << col;
    }
  }
}

TEST(MfmaExecTest, SwmmacF32K32Fp8MatchesSparseReference) {
  amdgpu::GpuMemory gpu_mem("rdna4_swmmac_fp8_exec_mem");
  amdgpu::L2Cache l2("rdna4_swmmac_fp8_exec_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 256;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create("rdna4_swmmac_fp8_exec", cfg, &gpu_mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 32u);
  wf->set_exec((1ULL << wf->wf_size()) - 1ULL);

  const uint32_t vb = wf->vgpr_alloc().base;
  const uint32_t a_base = vb + 0;
  const uint32_t b_base = vb + 4;
  const uint32_t c_base = vb + 20; // SWMMAC ties C to D.
  const uint32_t d_base = vb + 20;
  const uint32_t index_base = vb + 32;

  fill_vgprs(*cu, a_base, 40, wf->wf_size(), 0);

  constexpr uint32_t M = 16;
  constexpr uint32_t N = 16;
  constexpr uint32_t K = 32;
  constexpr uint32_t Groups = K / 4;
  const std::array<std::array<uint32_t, 2>, 4> pairs = {{{0u, 2u}, {1u, 3u}, {0u, 1u}, {2u, 3u}}};

  auto a_value = [](uint32_t row, uint32_t group, uint32_t slot) {
    return static_cast<float>(static_cast<int>((row + 2u * group + slot) % 5u) - 2);
  };
  auto b_value = [](uint32_t k, uint32_t col) {
    return static_cast<float>(static_cast<int>((col + 3u * k) % 5u) - 2);
  };
  auto c_value = [](uint32_t row, uint32_t col) {
    return static_cast<float>(static_cast<int>((2u * row + col) % 7u) - 3);
  };

  for (uint32_t row = 0; row < M; ++row) {
    for (uint32_t group = 0; group < Groups; ++group) {
      const auto pair = pairs[(row + group) % pairs.size()];
      const uint32_t index_lane = row + 16u * (group / 4u);
      const uint32_t field = pair[0] | (pair[1] << 2u);
      const uint32_t index_shift = 4u * (group & 3u);
      const uint32_t old_index = cu->read_vgpr(index_base, index_lane);
      cu->write_vgpr(index_base, index_lane, old_index | (field << index_shift));
      for (uint32_t slot = 0; slot < 2; ++slot) {
        const uint32_t compressed_k = 2u * group + slot;
        const auto loc = amdgpu::swmmac_a_input_loc<M, K>(row, compressed_k, 8);
        write_packed_byte(*cu, a_base + loc.vgpr_offset, loc.lane, loc.sub_element,
                          util::f32_to_fp8_e4m3_rne(a_value(row, group, slot)));
      }
    }
  }

  for (uint32_t k = 0; k < K; ++k) {
    for (uint32_t col = 0; col < N; ++col) {
      const auto loc = amdgpu::swmmac_b_input_loc<N, K>(col, k, 8);
      write_packed_byte(*cu, b_base + loc.vgpr_offset, loc.lane, loc.sub_element,
                        util::f32_to_fp8_e4m3_rne(b_value(k, col)));
    }
  }

  for (uint32_t row = 0; row < M; ++row) {
    for (uint32_t col = 0; col < N; ++col) {
      const auto out = amdgpu::wmma_output_loc_32<M, N>(row, col);
      cu->write_vgpr(c_base + out.reg, out.lane, std::bit_cast<uint32_t>(c_value(row, col)));
    }
  }

  ASSERT_NO_FATAL_FAILURE(
      mma_test::execute(*cu, *wf,
                        rdna4::build_vop3p(rdna4::kVSwmmacF3216x16x32Fp8Fp8Vop3p,
                                           {.vdst = uint8_t(d_base - vb),
                                            .src0 = uint16_t(256 + a_base - vb),
                                            .src1 = uint16_t(256 + b_base - vb),
                                            .src2 = uint16_t(256 + index_base - vb)})));

  for (uint32_t row = 0; row < M; ++row) {
    for (uint32_t col = 0; col < N; ++col) {
      float ref = c_value(row, col);
      for (uint32_t group = 0; group < Groups; ++group) {
        const auto pair = pairs[(row + group) % pairs.size()];
        for (uint32_t slot = 0; slot < 2; ++slot) {
          const uint32_t k = 4u * group + pair[slot];
          const float av =
              util::fp8_e4m3_to_f32(util::f32_to_fp8_e4m3_rne(a_value(row, group, slot)));
          const float bv = util::fp8_e4m3_to_f32(util::f32_to_fp8_e4m3_rne(b_value(k, col)));
          ref += av * bv;
        }
      }
      const auto out = amdgpu::wmma_output_loc_32<M, N>(row, col);
      EXPECT_EQ(cu->read_vgpr(d_base + out.reg, out.lane), std::bit_cast<uint32_t>(ref))
          << "row=" << row << " col=" << col;
    }
  }

  wf->halt();
}

TEST(MfmaExecTest, WmmaF8f6f4K128InputLocUsesPairAwareSubbyteLayouts) {
  auto ab6 = amdgpu::wmma_f8f6f4_input_loc<16, 128>(/*i=*/3, /*k=*/4, 6,
                                                    /*mixed_subbyte=*/false);
  EXPECT_EQ(ab6.lane, 19u);
  EXPECT_EQ(ab6.vgpr_offset, 0u);
  EXPECT_EQ(ab6.bit_offset, 0u);
  EXPECT_EQ(ab6.data_bits, 6u);

  auto ab4 = amdgpu::wmma_f8f6f4_input_loc<16, 128>(/*i=*/3, /*k=*/4, 4,
                                                    /*mixed_subbyte=*/false);
  EXPECT_EQ(ab4.lane, 19u);
  EXPECT_EQ(ab4.vgpr_offset, 0u);
  EXPECT_EQ(ab4.bit_offset, 0u);
  EXPECT_EQ(ab4.data_bits, 4u);

  auto mixed6 = amdgpu::wmma_f8f6f4_input_loc<16, 128>(/*i=*/3, /*k=*/4, 6,
                                                       /*mixed_subbyte=*/true);
  EXPECT_EQ(mixed6.lane, 3u);
  EXPECT_EQ(mixed6.vgpr_offset, 0u);
  EXPECT_EQ(mixed6.bit_offset, 24u);

  auto mixed4 = amdgpu::wmma_f8f6f4_input_loc<16, 128>(/*i=*/3, /*k=*/31, 4,
                                                       /*mixed_subbyte=*/true);
  EXPECT_EQ(mixed4.lane, 3u);
  EXPECT_EQ(mixed4.vgpr_offset, 3u);
  EXPECT_EQ(mixed4.bit_offset, 28u);

  auto ab8 = amdgpu::wmma_f8f6f4_input_loc<16, 128>(/*i=*/3, /*k=*/4, 8,
                                                    /*mixed_subbyte=*/false);
  EXPECT_EQ(ab8.lane, 3u);
  EXPECT_EQ(ab8.vgpr_offset, 1u);
  EXPECT_EQ(ab8.sub_element, 0u);

  EXPECT_EQ(amdgpu::wmma_f8f6f4_scale_byte(/*k=*/4, /*data_bits=*/6,
                                           /*mixed_pair=*/false, /*scale16=*/false),
            1u);
  EXPECT_EQ(amdgpu::wmma_f8f6f4_scale_byte(/*k=*/32, /*data_bits=*/6,
                                           /*mixed_pair=*/false, /*scale16=*/true),
            1u);
  EXPECT_EQ(amdgpu::wmma_f8f6f4_scale_byte(/*k=*/64, /*data_bits=*/4,
                                           /*mixed_pair=*/false, /*scale16=*/true),
            4u);
  EXPECT_EQ(amdgpu::wmma_f8f6f4_scale_byte(/*k=*/32, /*data_bits=*/4,
                                           /*mixed_pair=*/true, /*scale16=*/false),
            1u);
  EXPECT_EQ(amdgpu::wmma_f8f6f4_scale_byte(/*k=*/36, /*data_bits=*/4,
                                           /*mixed_pair=*/true, /*scale16=*/true),
            3u);
}

TEST(MfmaExecTest, WmmaF8f6f4K128InputLocMatchesOperandLayoutsExhaustively) {
  for (uint32_t data_bits : {4u, 6u, 8u}) {
    for (uint32_t index = 0; index < 16; ++index) {
      for (uint32_t k = 0; k < 128; ++k) {
        SCOPED_TRACE(::testing::Message()
                     << "data_bits=" << data_bits << " index=" << index << " k=" << k);
        uint32_t expected_lane;
        uint32_t expected_slot;
        if (data_bits == 8) {
          expected_lane = index + 16u * ((k >> 4u) & 1u);
          expected_slot = (k & 15u) + 16u * (k >> 5u);
        } else {
          expected_lane = index + 16u * ((k >> 2u) & 1u);
          const uint32_t expected_reg = ((k >> 1u) & 1u) + 2u * ((k >> 3u) & 1u) +
                                        4u * ((k >> 4u) & 1u) + 8u * ((k >> 5u) & 1u) +
                                        16u * ((k >> 6u) & 1u);
          expected_slot = 2u * expected_reg + (k & 1u);
        }
        const uint32_t expected_bit = expected_slot * data_bits;
        const auto actual =
            amdgpu::wmma_f8f6f4_input_loc<16, 128>(index, k, data_bits, /*mixed_subbyte=*/false);
        EXPECT_EQ(actual.lane, expected_lane);
        EXPECT_EQ(actual.vgpr_offset, expected_bit / 32u);
        EXPECT_EQ(actual.bit_offset, expected_bit % 32u);
        EXPECT_EQ(actual.data_bits, data_bits);
      }
    }
  }

  for (uint32_t data_bits : {4u, 6u}) {
    for (uint32_t index = 0; index < 16; ++index) {
      for (uint32_t k = 0; k < 128; ++k) {
        SCOPED_TRACE(::testing::Message()
                     << "mixed data_bits=" << data_bits << " index=" << index << " k=" << k);
        const uint32_t expected_lane = index + 16u * ((k >> 5u) & 1u);
        // Mixed 8-bit/sub-byte operands pair contiguous groups of 16/32 K
        // values. The decoded one-hot execution test checks the pairing.
        const uint32_t expected_slot = 32u * (k / 64u) + (k % 32u);
        const uint32_t expected_bit = expected_slot * data_bits;
        const auto actual =
            amdgpu::wmma_f8f6f4_input_loc<16, 128>(index, k, data_bits, /*mixed_subbyte=*/true);
        EXPECT_EQ(actual.lane, expected_lane);
        EXPECT_EQ(actual.vgpr_offset, expected_bit / 32u);
        EXPECT_EQ(actual.bit_offset, expected_bit % 32u);
        EXPECT_EQ(actual.data_bits, data_bits);
      }
    }
  }
}

TEST(MfmaExecTest, Cdna5BlockScaledWmmaUsesContiguousKBlocks) {
  for (uint32_t data_bits : {4u, 6u, 8u}) {
    const uint32_t block_elems = data_bits == 8 ? 16u : 32u;
    for (uint32_t index = 0; index < 16; ++index) {
      for (uint32_t k = 0; k < 128; ++k) {
        SCOPED_TRACE(::testing::Message()
                     << "data_bits=" << data_bits << " index=" << index << " k=" << k);
        const uint32_t expected_lane = index + 16u * ((k / block_elems) & 1u);
        const uint32_t expected_slot = (k / (2u * block_elems)) * block_elems + (k % block_elems);
        const uint32_t expected_bit = expected_slot * data_bits;
        const auto actual = amdgpu::wmma_block_scaled_input_loc<16, 128>(index, k, data_bits);
        EXPECT_EQ(actual.lane, expected_lane);
        EXPECT_EQ(actual.vgpr_offset, expected_bit / 32u);
        EXPECT_EQ(actual.bit_offset, expected_bit % 32u);
      }
    }
  }

  for (uint32_t k = 0; k < 128; ++k) {
    EXPECT_EQ(amdgpu::wmma_block_scale_byte(k, /*scale16=*/false), k / 32u);
    EXPECT_EQ(amdgpu::wmma_block_scale_byte(k, /*scale16=*/true), k / 16u);
  }
}

TEST(MfmaExecTest, Cdna4ScaledMfmaInputLocMatchesDenseF8F6F4Layout) {
  constexpr std::array<uint32_t, 3> widths = {8, 6, 4};
  for (const auto &[dim, k_size] :
       std::array<std::pair<uint32_t, uint32_t>, 2>{{{16, 128}, {32, 64}}}) {
    for (uint32_t data_bits : widths) {
      for (uint32_t index = 0; index < dim; ++index) {
        for (uint32_t k = 0; k < k_size; ++k) {
          SCOPED_TRACE(::testing::Message()
                       << "dim=" << dim << " k_size=" << k_size << " data_bits=" << data_bits
                       << " index=" << index << " k=" << k);
          const auto actual = amdgpu::mfma_scale_f8f6f4_input_loc(dim, k_size, index, k, data_bits);
          const auto expected =
              amdgpu::input_loc(dim, k_size, /*B=*/1, index, k, /*b=*/0, data_bits);
          EXPECT_EQ(actual.vgpr_offset, expected.vgpr_offset);
          EXPECT_EQ(actual.lane, expected.lane);
          EXPECT_EQ(actual.sub_element, expected.sub_element);
          EXPECT_EQ(actual.bit_offset, expected.bit_offset);
          EXPECT_EQ(actual.data_bits, expected.data_bits);
        }
      }
    }
  }
}

TEST(MfmaExecTest, WmmaF4_32x16x128UsesConsecutiveM16ALayoutAndScaleLane) {
  auto row0 = amdgpu::wmma_a_input_loc<32, 128>(/*row=*/0, /*k=*/0, 4, 4);
  EXPECT_EQ(row0.lane, 0u);
  EXPECT_EQ(row0.vgpr_offset, 0u);
  EXPECT_EQ(row0.bit_offset, 0u);

  auto row8 = amdgpu::wmma_a_input_loc<32, 128>(/*row=*/8, /*k=*/0, 4, 4);
  EXPECT_EQ(row8.lane, 8u);
  EXPECT_EQ(row8.vgpr_offset, 0u);
  EXPECT_EQ(row8.bit_offset, 0u);

  auto row16 = amdgpu::wmma_a_input_loc<32, 128>(/*row=*/16, /*k=*/4, 4, 4);
  EXPECT_EQ(row16.lane, 16u);
  EXPECT_EQ(row16.vgpr_offset, 8u);
  EXPECT_EQ(row16.bit_offset, 0u);

  auto row24 = amdgpu::wmma_a_input_loc<32, 128>(/*row=*/24, /*k=*/7, 4, 4);
  EXPECT_EQ(row24.lane, 24u);
  EXPECT_EQ(row24.vgpr_offset, 8u);
  EXPECT_EQ(row24.bit_offset, 12u);

  EXPECT_EQ((amdgpu::wmma_a_scale_lane<32, 128>(/*row=*/0, 0, 4, 4)), 0u);
  EXPECT_EQ((amdgpu::wmma_a_scale_lane<32, 128>(/*row=*/8, 0, 4, 4)), 8u);
  EXPECT_EQ((amdgpu::wmma_a_scale_lane<32, 128>(/*row=*/16, 0, 4, 4)), 16u);
  EXPECT_EQ((amdgpu::wmma_a_scale_lane<32, 128>(/*row=*/24, 0, 4, 4)), 24u);
}

// The M=32 A layout is represented by two consecutive M=16 slices.
TEST(MfmaExecTest, WmmaF4_32x16x128ALayoutMatchesConsecutiveM16Slices) {
  const auto split_a_loc = [](uint32_t row, uint32_t k) {
    auto loc = amdgpu::wmma_f8f6f4_input_loc<16, 128>(row % 16, k, 4,
                                                      /*mixed_subbyte=*/false);
    loc.vgpr_offset += 8 * (row / 16);
    return loc;
  };

  for (uint32_t row = 0; row < 32; ++row) {
    for (uint32_t k = 0; k < 128; ++k) {
      SCOPED_TRACE(::testing::Message() << "row=" << row << " k=" << k);
      const auto actual = amdgpu::wmma_a_input_loc<32, 128>(row, k, 4, 4);
      const auto expected = split_a_loc(row, k);
      ASSERT_EQ(actual.lane, expected.lane);
      ASSERT_EQ(actual.vgpr_offset, expected.vgpr_offset);
      ASSERT_EQ(actual.bit_offset, expected.bit_offset);
      ASSERT_EQ(actual.data_bits, expected.data_bits);
    }
  }
}

// C and D use the same consecutive row slices as A.
TEST(MfmaExecTest, WmmaF4_32x16x128CDLayoutMatchesConsecutiveM16Slices) {
  const auto split_output_loc = [](uint32_t row, uint32_t col) {
    auto loc = amdgpu::wmma_output_loc_32<16, 16>(row % 16, col);
    loc.reg += 8 * (row / 16);
    return loc;
  };

  for (uint32_t row = 0; row < 32; ++row) {
    for (uint32_t col = 0; col < 16; ++col) {
      SCOPED_TRACE(::testing::Message() << "row=" << row << " col=" << col);
      const auto actual = amdgpu::wmma_output_loc_32<32, 16>(row, col);
      const auto expected = split_output_loc(row, col);
      ASSERT_EQ(actual.reg, expected.reg);
      ASSERT_EQ(actual.lane, expected.lane);
    }
  }
}

// A-scale lane selection follows the row index directly.
TEST(MfmaExecTest, WmmaF4_32x16x128AScaleLaneMatchesRow) {
  for (uint32_t row = 0; row < 32; ++row) {
    SCOPED_TRACE(::testing::Message() << "row=" << row);
    const uint32_t actual = amdgpu::wmma_a_scale_lane<32, 128>(row, /*scale_select=*/0, 4, 4);
    ASSERT_EQ(actual, row);
  }
}

TEST(MfmaExecTest, OutputLoc32_4x4) {
  // 4x4 matrix, block 0: reg = column index, lane = row index.
  auto loc = amdgpu::output_loc_32(4, 4, /*col=*/2, /*row=*/1, /*b=*/0);
  EXPECT_EQ(loc.reg, 2u);
  EXPECT_EQ(loc.lane, 1u);
}

TEST(MfmaExecTest, DstBaseMapsCdna1OprAccvgprRange) {
  // CDNA1 types MFMA/accvgpr destinations as OPR_ACCVGPR, canonicalized into
  // [768, 1023] (OPR_ACCVGPR_ACC_MIN = 768). acc0 -> vb + ACC_VGPR_OFFSET, not
  // vb + ACC_VGPR_OFFSET + 256 (the pre-fix bug from the shared -512 fold).
  EXPECT_EQ(amdgpu::dst_base(/*vb=*/100, /*ev=*/768, /*acc_cd=*/1),
            100u + amdgpu::ACC_VGPR_OFFSET + 0u);
  EXPECT_EQ(amdgpu::dst_base(/*vb=*/100, /*ev=*/770, /*acc_cd=*/1),
            100u + amdgpu::ACC_VGPR_OFFSET + 2u);
}

TEST(MfmaExecTest, DstBaseMapsCdna2To4AccAndVgprRanges) {
  // CDNA2-4: acc destination via OpSel sits at [512, 767] (acc0 = 512); an
  // ordinary VGPR destination (acc_cd=0, ev 0-255) stays in the arch bank.
  EXPECT_EQ(amdgpu::dst_base(/*vb=*/100, /*ev=*/512, /*acc_cd=*/1),
            100u + amdgpu::ACC_VGPR_OFFSET + 0u);
  EXPECT_EQ(amdgpu::dst_base(/*vb=*/100, /*ev=*/5, /*acc_cd=*/1),
            100u + amdgpu::ACC_VGPR_OFFSET + 5u);
  EXPECT_EQ(amdgpu::dst_base(/*vb=*/100, /*ev=*/5, /*acc_cd=*/0), 100u + 5u);
}

TEST(MfmaExecTest, ResolveAccConstant) {
  // Encoding value 0-255 = inline constant. The callback should be invoked.
  uint32_t const_acc = 0;
  uint32_t result = amdgpu::resolve_acc<amdgpu::AccMode::Unified>(
      /*vb=*/100, /*dst=*/200, /*src2_ev=*/128, const_acc, [&]() -> uint32_t { return 42u; });
  EXPECT_EQ(const_acc, 42u);
  EXPECT_EQ(result, 200u); // Returns dst when constant.
}

TEST(MfmaExecTest, ResolveAccVgpr) {
  // Encoding value 256-511 = VGPR.
  uint32_t const_acc = 0;
  uint32_t result = amdgpu::resolve_acc<amdgpu::AccMode::Unified>(
      /*vb=*/100, /*dst=*/200, /*src2_ev=*/260, const_acc, [&]() -> uint32_t { return 99u; });
  EXPECT_EQ(const_acc, amdgpu::ACC_FROM_VGPR);
  EXPECT_EQ(result, 100u + 4u); // vb + (260 - 256)
}

TEST(MfmaExecTest, ResolveAccAccVgpr) {
  // Encoding value 768-1023 = AccVGPR (unified alias).
  uint32_t const_acc = 0;
  uint32_t result = amdgpu::resolve_acc<amdgpu::AccMode::Unified>(
      /*vb=*/100, /*dst=*/200, /*src2_ev=*/770, const_acc, [&]() -> uint32_t { return 99u; });
  EXPECT_EQ(const_acc, amdgpu::ACC_FROM_VGPR);
  EXPECT_EQ(result, 100u + amdgpu::ACC_VGPR_OFFSET + 2u);
}

// ---------------------------------------------------------------------------
// L2 cache tests
// ---------------------------------------------------------------------------

TEST(L2CacheTest, UcStoreInvalidatesResidentLineBeforeAtomicRmw) {
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  l2.set_backing_memory(&mem);

  constexpr uint64_t kAddr = 0x2000;
  mem.write32(kAddr, 1);

  uint32_t first_old = 0;
  ASSERT_EQ(l2.atomic_rmw(kAddr, sizeof(uint32_t),
                          [&](uint8_t *line, uint32_t offset) {
                            std::memcpy(&first_old, line + offset, sizeof(first_old));
                            std::memcpy(line + offset, &first_old, sizeof(first_old));
                          }),
            amdgpu::VmAccessOutcome::Complete);
  ASSERT_EQ(first_old, 1u);

  const uint32_t unlocked = 0;
  l2.write(kAddr, reinterpret_cast<const uint8_t *>(&unlocked), sizeof(unlocked),
           amdgpu::Mtype::UC);

  uint32_t second_old = 1;
  ASSERT_EQ(l2.atomic_rmw(kAddr, sizeof(uint32_t),
                          [&](uint8_t *line, uint32_t offset) {
                            std::memcpy(&second_old, line + offset, sizeof(second_old));
                            std::memcpy(line + offset, &second_old, sizeof(second_old));
                          }),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(second_old, 0u);
}

TEST(L2CacheTest, AtomicRmwRefetchesLinesCachedByAnotherXcd) {
  amdgpu::GpuMemory mem("test_mem");
  auto coherence = std::make_shared<amdgpu::DeviceCacheCoherence>();
  amdgpu::L2Cache first_l2("first_l2", coherence);
  amdgpu::L2Cache second_l2("second_l2", coherence);
  first_l2.set_backing_memory(&mem);
  second_l2.set_backing_memory(&mem);

  constexpr uint64_t kAddr = 0x2040;
  mem.write32(kAddr, 1);

  auto atomic_add = [&](amdgpu::L2Cache &l2, uint32_t increment) {
    uint32_t old_value = 0;
    EXPECT_EQ(l2.atomic_rmw(kAddr, sizeof(uint32_t),
                            [&](uint8_t *line, uint32_t offset) {
                              std::memcpy(&old_value, line + offset, sizeof(old_value));
                              const uint32_t new_value = old_value + increment;
                              std::memcpy(line + offset, &new_value, sizeof(new_value));
                            }),
              amdgpu::VmAccessOutcome::Complete);
    return old_value;
  };

  EXPECT_EQ(atomic_add(first_l2, 0), 1u);
  EXPECT_EQ(atomic_add(second_l2, 0), 1u);
  EXPECT_EQ(atomic_add(first_l2, 1), 1u);
  EXPECT_EQ(atomic_add(second_l2, 1), 2u);
  EXPECT_EQ(mem.read32(kAddr), 3u);
}

TEST(L2CacheTest, UcReadFlushesDirtyResidentLine) {
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  l2.set_backing_memory(&mem);

  constexpr uint64_t kAddr = 0x2080;
  mem.write32(kAddr, 7);

  uint8_t line[amdgpu::L2Cache::LINE_SIZE] = {};
  uint32_t dirty_value = 9;
  std::memcpy(line, &dirty_value, sizeof(dirty_value));
  l2.writeback_line(kAddr, line, amdgpu::Mtype::RW);

  uint32_t read_value = 0;
  l2.read(kAddr, reinterpret_cast<uint8_t *>(&read_value), sizeof(read_value), amdgpu::Mtype::UC);
  EXPECT_EQ(read_value, 9u);
}

TEST(L2CacheTest, UcReadCrossingLineBoundaryFlushesBothDirtyResidentLines) {
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  l2.set_backing_memory(&mem);

  constexpr uint64_t kBase = 0x3000;
  constexpr uint64_t kAddr = kBase + amdgpu::L2Cache::LINE_SIZE - 4;
  static_assert((kBase & (amdgpu::L2Cache::LINE_SIZE - 1)) == 0);

  std::array<uint8_t, amdgpu::L2Cache::LINE_SIZE> first_line{};
  std::array<uint8_t, amdgpu::L2Cache::LINE_SIZE> second_line{};
  for (uint32_t i = 0; i < amdgpu::L2Cache::LINE_SIZE; ++i) {
    first_line[i] = static_cast<uint8_t>(0x10u + i);
    second_line[i] = static_cast<uint8_t>(0x80u + i);
    mem.write8(kBase + i, 0xA0u);
    mem.write8(kBase + amdgpu::L2Cache::LINE_SIZE + i, 0xB0u);
  }

  l2.writeback_line(kBase, first_line.data(), amdgpu::Mtype::RW);
  l2.writeback_line(kBase + amdgpu::L2Cache::LINE_SIZE, second_line.data(), amdgpu::Mtype::RW);

  std::array<uint8_t, 8> read_value{};
  l2.read(kAddr, read_value.data(), read_value.size(), amdgpu::Mtype::UC);

  for (uint32_t i = 0; i < 4; ++i) {
    EXPECT_EQ(read_value[i], first_line[amdgpu::L2Cache::LINE_SIZE - 4 + i])
        << "first line byte " << i;
    EXPECT_EQ(read_value[4 + i], second_line[i]) << "second line byte " << i;
  }
}

TEST(L2CacheTest, UcWriteCrossingLineBoundaryFlushesBothDirtyResidentLines) {
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  l2.set_backing_memory(&mem);

  constexpr uint64_t kBase = 0x4000;
  constexpr uint64_t kAddr = kBase + amdgpu::L2Cache::LINE_SIZE - 4;
  static_assert((kBase & (amdgpu::L2Cache::LINE_SIZE - 1)) == 0);

  std::array<uint8_t, amdgpu::L2Cache::LINE_SIZE> first_line{};
  std::array<uint8_t, amdgpu::L2Cache::LINE_SIZE> second_line{};
  for (uint32_t i = 0; i < amdgpu::L2Cache::LINE_SIZE; ++i) {
    first_line[i] = static_cast<uint8_t>(0x20u + i);
    second_line[i] = static_cast<uint8_t>(0x90u + i);
    mem.write8(kBase + i, 0xC0u);
    mem.write8(kBase + amdgpu::L2Cache::LINE_SIZE + i, 0xD0u);
  }

  l2.writeback_line(kBase, first_line.data(), amdgpu::Mtype::RW);
  l2.writeback_line(kBase + amdgpu::L2Cache::LINE_SIZE, second_line.data(), amdgpu::Mtype::RW);

  const std::array<uint8_t, 8> store_value = {0x01u, 0x02u, 0x03u, 0x04u,
                                              0x05u, 0x06u, 0x07u, 0x08u};
  l2.write(kAddr, store_value.data(), store_value.size(), amdgpu::Mtype::UC);

  for (uint32_t i = 0; i < 4; ++i) {
    EXPECT_EQ(mem.read8(kAddr + i), store_value[i]) << "first line store byte " << i;
    EXPECT_EQ(mem.read8(kAddr + 4 + i), store_value[4 + i]) << "second line store byte " << i;
  }
  EXPECT_EQ(mem.read8(kBase), first_line[0])
      << "dirty byte outside the first-line UC store should be preserved";
  EXPECT_EQ(mem.read8(kBase + amdgpu::L2Cache::LINE_SIZE + 4), second_line[4])
      << "dirty byte outside the second-line UC store should be preserved";
}

TEST(L1ScalarCacheTest, UcReadInvalidatesResidentWriteThroughLine) {
  test::LegacyGpuMemoryFixture mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::L1ScalarCache l1(&l2);
  l2.set_backing_memory(&mem);
  l2.set_gpu_vm(&mem.gpu_vm());
  l1.set_gpu_vm(&mem.gpu_vm());

  constexpr uint32_t kVmid = 1;
  constexpr uint64_t kAddr = 0x5000;
  constexpr uint32_t kBackingValue = 0x11111111;
  constexpr uint32_t kStoredValue = 0x22222222;
  constexpr uint32_t kReloadValue = 0x33333333;

  std::array<uint8_t, KfdProcess::kPageSize> backing{};
  KfdProcess::PageTable page_table;
  util::DistributedSharedMutex page_table_mutex;
  page_table[kAddr >> KfdProcess::kPageShift] = {backing.data(), amdgpu::Mtype::RW};
  mem.register_process(kVmid, &page_table, &page_table_mutex);

  mem.write32(kAddr, kBackingValue, kVmid);
  l1.store(kAddr, /*num_dwords=*/1, &kStoredValue, kVmid);

  {
    std::unique_lock lock(page_table_mutex);
    page_table[kAddr >> KfdProcess::kPageShift].mtype = amdgpu::Mtype::UC;
  }
  uint32_t read_value = 0;
  l1.load(kAddr, /*num_dwords=*/1, &read_value, kVmid);

  EXPECT_EQ(read_value, kStoredValue);
  EXPECT_EQ(mem.read32(kAddr, kVmid), kStoredValue);

  l2.write(kAddr, reinterpret_cast<const uint8_t *>(&kReloadValue), sizeof(kReloadValue),
           amdgpu::Mtype::RW, kVmid);
  {
    std::unique_lock lock(page_table_mutex);
    page_table[kAddr >> KfdProcess::kPageShift].mtype = amdgpu::Mtype::RW;
  }

  read_value = 0;
  l1.load(kAddr, /*num_dwords=*/1, &read_value, kVmid);
  EXPECT_EQ(read_value, kReloadValue);
}

TEST(L1ScalarCacheTest, UcLoadBytesInvalidatesResidentWriteThroughLine) {
  test::LegacyGpuMemoryFixture mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::L1ScalarCache l1(&l2);
  l2.set_backing_memory(&mem);
  l2.set_gpu_vm(&mem.gpu_vm());
  l1.set_gpu_vm(&mem.gpu_vm());

  constexpr uint32_t kVmid = 4;
  constexpr uint64_t kAddr = 0x5400;
  constexpr uint32_t kBackingValue = 0x11111111;
  constexpr uint32_t kStoredValue = 0x44332211;
  constexpr uint32_t kReloadValue = 0x88776655;

  std::array<uint8_t, KfdProcess::kPageSize> backing{};
  KfdProcess::PageTable page_table;
  util::DistributedSharedMutex page_table_mutex;
  page_table[kAddr >> KfdProcess::kPageShift] = {backing.data(), amdgpu::Mtype::RW};
  mem.register_process(kVmid, &page_table, &page_table_mutex);

  mem.write32(kAddr, kBackingValue, kVmid);
  l1.store(kAddr, /*num_dwords=*/1, &kStoredValue, kVmid);

  {
    std::unique_lock lock(page_table_mutex);
    page_table[kAddr >> KfdProcess::kPageShift].mtype = amdgpu::Mtype::UC;
  }

  std::array<uint8_t, 2> read_bytes{};
  l1.load_bytes(kAddr + 1, read_bytes.size(), read_bytes.data(), kVmid);

  EXPECT_EQ(read_bytes[0], 0x22);
  EXPECT_EQ(read_bytes[1], 0x33);
  EXPECT_EQ(mem.read32(kAddr, kVmid), kStoredValue);

  l2.write(kAddr, reinterpret_cast<const uint8_t *>(&kReloadValue), sizeof(kReloadValue),
           amdgpu::Mtype::RW, kVmid);
  {
    std::unique_lock lock(page_table_mutex);
    page_table[kAddr >> KfdProcess::kPageShift].mtype = amdgpu::Mtype::RW;
  }

  read_bytes.fill(0);
  l1.load_bytes(kAddr + 1, read_bytes.size(), read_bytes.data(), kVmid);
  EXPECT_EQ(read_bytes[0], 0x66);
  EXPECT_EQ(read_bytes[1], 0x77);
}

TEST(L1ScalarCacheTest, CcReadInvalidatesResidentWriteThroughLine) {
  test::LegacyGpuMemoryFixture mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::L1ScalarCache l1(&l2);
  l2.set_backing_memory(&mem);
  l2.set_gpu_vm(&mem.gpu_vm());
  l1.set_gpu_vm(&mem.gpu_vm());

  constexpr uint32_t kVmid = 5;
  constexpr uint64_t kAddr = 0x5800;
  constexpr uint32_t kBackingValue = 0x11111111;
  constexpr uint32_t kStoredValue = 0x22222222;
  constexpr uint32_t kReloadValue = 0x33333333;

  std::array<uint8_t, KfdProcess::kPageSize> backing{};
  KfdProcess::PageTable page_table;
  util::DistributedSharedMutex page_table_mutex;
  page_table[kAddr >> KfdProcess::kPageShift] = {backing.data(), amdgpu::Mtype::RW};
  mem.register_process(kVmid, &page_table, &page_table_mutex);

  mem.write32(kAddr, kBackingValue, kVmid);
  l1.store(kAddr, /*num_dwords=*/1, &kStoredValue, kVmid);

  {
    std::unique_lock lock(page_table_mutex);
    page_table[kAddr >> KfdProcess::kPageShift].mtype = amdgpu::Mtype::CC;
  }
  uint32_t read_value = 0;
  l1.load(kAddr, /*num_dwords=*/1, &read_value, kVmid);

  EXPECT_EQ(read_value, kStoredValue);
  EXPECT_EQ(mem.read32(kAddr, kVmid), kStoredValue);

  l2.write(kAddr, reinterpret_cast<const uint8_t *>(&kReloadValue), sizeof(kReloadValue),
           amdgpu::Mtype::RW, kVmid);
  {
    std::unique_lock lock(page_table_mutex);
    page_table[kAddr >> KfdProcess::kPageShift].mtype = amdgpu::Mtype::RW;
  }

  read_value = 0;
  l1.load(kAddr, /*num_dwords=*/1, &read_value, kVmid);
  EXPECT_EQ(read_value, kReloadValue);
}

TEST(L1ScalarCacheTest, CcLoadBytesInvalidatesResidentWriteThroughLine) {
  test::LegacyGpuMemoryFixture mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::L1ScalarCache l1(&l2);
  l2.set_backing_memory(&mem);
  l2.set_gpu_vm(&mem.gpu_vm());
  l1.set_gpu_vm(&mem.gpu_vm());

  constexpr uint32_t kVmid = 6;
  constexpr uint64_t kAddr = 0x5C00;
  constexpr uint32_t kBackingValue = 0x11111111;
  constexpr uint32_t kStoredValue = 0x44332211;
  constexpr uint32_t kReloadValue = 0x88776655;

  std::array<uint8_t, KfdProcess::kPageSize> backing{};
  KfdProcess::PageTable page_table;
  util::DistributedSharedMutex page_table_mutex;
  page_table[kAddr >> KfdProcess::kPageShift] = {backing.data(), amdgpu::Mtype::RW};
  mem.register_process(kVmid, &page_table, &page_table_mutex);

  mem.write32(kAddr, kBackingValue, kVmid);
  l1.store(kAddr, /*num_dwords=*/1, &kStoredValue, kVmid);

  {
    std::unique_lock lock(page_table_mutex);
    page_table[kAddr >> KfdProcess::kPageShift].mtype = amdgpu::Mtype::CC;
  }

  std::array<uint8_t, 2> read_bytes{};
  l1.load_bytes(kAddr + 1, read_bytes.size(), read_bytes.data(), kVmid);

  EXPECT_EQ(read_bytes[0], 0x22);
  EXPECT_EQ(read_bytes[1], 0x33);
  EXPECT_EQ(mem.read32(kAddr, kVmid), kStoredValue);

  l2.write(kAddr, reinterpret_cast<const uint8_t *>(&kReloadValue), sizeof(kReloadValue),
           amdgpu::Mtype::RW, kVmid);
  {
    std::unique_lock lock(page_table_mutex);
    page_table[kAddr >> KfdProcess::kPageShift].mtype = amdgpu::Mtype::RW;
  }

  read_bytes.fill(0);
  l1.load_bytes(kAddr + 1, read_bytes.size(), read_bytes.data(), kVmid);
  EXPECT_EQ(read_bytes[0], 0x66);
  EXPECT_EQ(read_bytes[1], 0x77);
}

TEST(L1ScalarCacheTest, UcWriteInvalidatesResidentLineBeforeBypassStore) {
  test::LegacyGpuMemoryFixture mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::L1ScalarCache l1(&l2);
  l2.set_backing_memory(&mem);
  l2.set_gpu_vm(&mem.gpu_vm());
  l1.set_gpu_vm(&mem.gpu_vm());

  constexpr uint32_t kVmid = 2;
  constexpr uint64_t kBase = 0x6000;
  constexpr uint64_t kStoreAddr = kBase + 4;
  constexpr uint32_t kStoredOutsideValue = 0x11111111;
  constexpr uint32_t kStoredTargetValue = 0x22222222;
  constexpr uint32_t kUcStoreValue = 0x33333333;

  std::array<uint8_t, KfdProcess::kPageSize> backing{};
  KfdProcess::PageTable page_table;
  util::DistributedSharedMutex page_table_mutex;
  page_table[kBase >> KfdProcess::kPageShift] = {backing.data(), amdgpu::Mtype::RW};
  mem.register_process(kVmid, &page_table, &page_table_mutex);

  const uint32_t stored_values[] = {kStoredOutsideValue, kStoredTargetValue};
  l1.store(kBase, /*num_dwords=*/2, stored_values, kVmid);

  {
    std::unique_lock lock(page_table_mutex);
    page_table[kBase >> KfdProcess::kPageShift].mtype = amdgpu::Mtype::UC;
  }
  l1.store(kStoreAddr, /*num_dwords=*/1, &kUcStoreValue, kVmid);
  l1.writeback_all(kVmid);

  EXPECT_EQ(mem.read32(kBase, kVmid), kStoredOutsideValue);
  EXPECT_EQ(mem.read32(kStoreAddr, kVmid), kUcStoreValue);
}

TEST(L1ScalarCacheTest, CcWriteInvalidatesResidentLineBeforeBypassStore) {
  test::LegacyGpuMemoryFixture mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::L1ScalarCache l1(&l2);
  l2.set_backing_memory(&mem);
  l2.set_gpu_vm(&mem.gpu_vm());
  l1.set_gpu_vm(&mem.gpu_vm());

  constexpr uint32_t kVmid = 7;
  constexpr uint64_t kBase = 0x6400;
  constexpr uint64_t kStoreAddr = kBase + 4;
  constexpr uint32_t kBackingOutsideValue = 0x01010101;
  constexpr uint32_t kBackingTargetValue = 0x02020202;
  constexpr uint32_t kStoredOutsideValue = 0x11111111;
  constexpr uint32_t kStoredTargetValue = 0x22222222;
  constexpr uint32_t kCcStoreValue = 0x33333333;

  std::array<uint8_t, KfdProcess::kPageSize> backing{};
  KfdProcess::PageTable page_table;
  util::DistributedSharedMutex page_table_mutex;
  page_table[kBase >> KfdProcess::kPageShift] = {backing.data(), amdgpu::Mtype::RW};
  mem.register_process(kVmid, &page_table, &page_table_mutex);

  mem.write32(kBase, kBackingOutsideValue, kVmid);
  mem.write32(kStoreAddr, kBackingTargetValue, kVmid);
  const uint32_t stored_values[] = {kStoredOutsideValue, kStoredTargetValue};
  l1.store(kBase, /*num_dwords=*/2, stored_values, kVmid);

  {
    std::unique_lock lock(page_table_mutex);
    page_table[kBase >> KfdProcess::kPageShift].mtype = amdgpu::Mtype::CC;
  }
  l1.store(kStoreAddr, /*num_dwords=*/1, &kCcStoreValue, kVmid);

  EXPECT_EQ(mem.read32(kBase, kVmid), kStoredOutsideValue);
  EXPECT_EQ(mem.read32(kStoreAddr, kVmid), kCcStoreValue);
}

TEST(L1ScalarCacheTest, WriteThroughStoresAndCleanEvictionReachBacking) {
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::L1ScalarCache l1(&l2);
  l2.set_backing_memory(&mem);

  constexpr uint64_t kBase = 0x9000;
  constexpr uint64_t kSetStride = uint64_t{1}
                                  << (amdgpu::L1ScalarCache::LINE_SIZE_BITS +
                                      std::bit_width(amdgpu::L1ScalarCache::NUM_SETS - 1));
  static_assert(amdgpu::L1ScalarCache::ASSOCIATIVITY == 4);

  std::array<uint64_t, 5> addrs{};
  std::array<uint32_t, 5> values{};
  for (uint32_t i = 0; i < addrs.size(); ++i) {
    addrs[i] = kBase + i * kSetStride;
    values[i] = 0x11110000u + i;
  }

  for (uint32_t i = 0; i < 4; ++i) {
    l1.store(addrs[i], /*num_dwords=*/1, &values[i]);
    EXPECT_EQ(mem.read32(addrs[i]), values[i]) << "line " << i;
  }

  l1.store(addrs[4], /*num_dwords=*/1, &values[4]);
  EXPECT_EQ(mem.read32(addrs[4]), values[4]);

  l1.writeback_all();
  for (uint32_t i = 0; i < addrs.size(); ++i) {
    EXPECT_EQ(mem.read32(addrs[i]), values[i]) << "line " << i;
  }
}

TEST(L1ScalarCacheTest, CacheableStoresWriteThroughBeforeWriteback) {
  constexpr uint32_t kVmid = 9;
  constexpr uint64_t kAddr = 0x6800;

  for (const auto mtype : {amdgpu::Mtype::RW, amdgpu::Mtype::WB, amdgpu::Mtype::NT}) {
    SCOPED_TRACE(static_cast<int>(mtype));
    test::LegacyGpuMemoryFixture mem("test_mem");
    amdgpu::L2Cache l2("test_l2");
    amdgpu::L1ScalarCache l1(&l2);
    l2.set_backing_memory(&mem);
    l2.set_gpu_vm(&mem.gpu_vm());
    l1.set_gpu_vm(&mem.gpu_vm());

    std::array<uint8_t, KfdProcess::kPageSize> backing{};
    KfdProcess::PageTable page_table;
    util::DistributedSharedMutex page_table_mutex;
    page_table[kAddr >> KfdProcess::kPageShift] = {backing.data(), mtype};
    mem.register_process(kVmid, &page_table, &page_table_mutex);

    const uint32_t value = 0xCAFE0000u + static_cast<uint32_t>(mtype);
    l1.store(kAddr, /*num_dwords=*/1, &value, kVmid);
    EXPECT_EQ(mem.read32(kAddr, kVmid), value);

    l1.writeback_all(kVmid);
    EXPECT_EQ(mem.read32(kAddr, kVmid), value);
    mem.unregister_process(kVmid);
  }
}

TEST(L1ScalarCacheTest, UnalignedStoreCrossingLineWritesThroughExactBytes) {
  test::LegacyGpuMemoryFixture mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::L1ScalarCache l1(&l2);
  l2.set_backing_memory(&mem);
  l2.set_gpu_vm(&mem.gpu_vm());
  l1.set_gpu_vm(&mem.gpu_vm());

  constexpr uint32_t kVmid = 10;
  constexpr uint64_t kPageBase = 0x7000;
  constexpr uint64_t kAddr = kPageBase + (uint64_t{1} << amdgpu::L1ScalarCache::LINE_SIZE_BITS) - 2;
  constexpr uint32_t kValue = 0x44332211;

  std::array<uint8_t, KfdProcess::kPageSize> backing{};
  backing.fill(0xA5);
  KfdProcess::PageTable page_table;
  util::DistributedSharedMutex page_table_mutex;
  page_table[kPageBase >> KfdProcess::kPageShift] = {backing.data(), amdgpu::Mtype::RW};
  mem.register_process(kVmid, &page_table, &page_table_mutex);

  l1.store(kAddr, /*num_dwords=*/1, &kValue, kVmid);

  std::array<uint8_t, sizeof(kValue)> expected{};
  std::memcpy(expected.data(), &kValue, sizeof(kValue));
  const size_t backing_offset = kAddr - kPageBase;
  EXPECT_EQ(backing[backing_offset - 1], 0xA5);
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(backing[backing_offset + i], expected[i]) << "byte " << i;
  }
  EXPECT_EQ(backing[backing_offset + expected.size()], 0xA5);

  l1.writeback_all(kVmid);
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(backing[backing_offset + i], expected[i]) << "byte after writeback " << i;
  }
  mem.unregister_process(kVmid);
}

TEST(L1ScalarCacheTest, ScalarWritebackDoesNotClobberAtomicAtDisjointAddress) {
  test::LegacyGpuMemoryFixture mem("test_mem");
  auto coherence = std::make_shared<amdgpu::DeviceCacheCoherence>();
  amdgpu::L2Cache l2a("l2a", coherence);
  amdgpu::L2Cache l2b("l2b", coherence);
  l2a.set_backing_memory(&mem);
  l2b.set_backing_memory(&mem);
  l2a.set_gpu_vm(&mem.gpu_vm());
  l2b.set_gpu_vm(&mem.gpu_vm());
  amdgpu::L1ScalarCache l1(&l2a);
  l1.set_gpu_vm(&mem.gpu_vm());

  constexpr uint32_t kVmid = 17;
  constexpr uint64_t kVa = 0x500000;
  constexpr uint32_t kScalarValue = 0x5A5A5A5A;
  std::array<uint8_t, KfdProcess::kPageSize> backing{};
  KfdProcess::PageTable page_table;
  util::DistributedSharedMutex page_table_mutex;
  page_table[kVa >> KfdProcess::kPageShift] = {backing.data(), amdgpu::Mtype::RW};
  mem.register_process(kVmid, &page_table, &page_table_mutex);

  l1.store(kVa + sizeof(uint32_t), /*num_dwords=*/1, &kScalarValue, kVmid);
  EXPECT_EQ(l2b.atomic_rmw(
                kVa, sizeof(uint32_t),
                [](uint8_t *storage, uint32_t offset) {
                  uint32_t value = 0;
                  std::memcpy(&value, storage + offset, sizeof(value));
                  ++value;
                  std::memcpy(storage + offset, &value, sizeof(value));
                },
                kVmid),
            amdgpu::VmAccessOutcome::Complete);

  l1.writeback_all(kVmid);
  EXPECT_EQ(mem.read32(kVa, kVmid), 1u);
  EXPECT_EQ(mem.read32(kVa + sizeof(uint32_t), kVmid), kScalarValue);
  mem.unregister_process(kVmid);
}

TEST(L1ScalarCacheTest, CleanEvictionDoesNotClobberAtomicAtDisjointAddress) {
  amdgpu::GpuMemory mem("test_mem");
  auto coherence = std::make_shared<amdgpu::DeviceCacheCoherence>();
  amdgpu::L2Cache l2a("l2a", coherence);
  amdgpu::L2Cache l2b("l2b", coherence);
  l2a.set_backing_memory(&mem);
  l2b.set_backing_memory(&mem);
  amdgpu::L1ScalarCache l1(&l2a);

  constexpr uint64_t kBase = 0x600000;
  constexpr uint64_t kSetStride = uint64_t{1}
                                  << (amdgpu::L1ScalarCache::LINE_SIZE_BITS +
                                      std::bit_width(amdgpu::L1ScalarCache::NUM_SETS - 1));
  constexpr uint32_t kScalarValue = 0x6B6B6B6B;
  l1.store(kBase + sizeof(uint32_t), /*num_dwords=*/1, &kScalarValue);
  EXPECT_EQ(l2b.atomic_rmw(kBase, sizeof(uint32_t),
                           [](uint8_t *storage, uint32_t offset) {
                             uint32_t value = 0;
                             std::memcpy(&value, storage + offset, sizeof(value));
                             ++value;
                             std::memcpy(storage + offset, &value, sizeof(value));
                           }),
            amdgpu::VmAccessOutcome::Complete);

  for (uint32_t i = 1; i <= amdgpu::L1ScalarCache::ASSOCIATIVITY; ++i) {
    uint32_t ignored = 0;
    l1.load(kBase + i * kSetStride, /*num_dwords=*/1, &ignored);
  }

  EXPECT_EQ(mem.read32(kBase), 1u);
  EXPECT_EQ(mem.read32(kBase + sizeof(uint32_t)), kScalarValue);
}

TEST(L1ScalarCacheTest, UcAndCcFlushDoNotClobberAtomicAtDisjointAddress) {
  constexpr uint32_t kVmid = 18;
  constexpr uint64_t kVa = 0x700000;
  constexpr uint32_t kScalarValue = 0x7C7C7C7C;

  for (const auto mtype : {amdgpu::Mtype::UC, amdgpu::Mtype::CC}) {
    SCOPED_TRACE(static_cast<int>(mtype));
    test::LegacyGpuMemoryFixture mem("test_mem");
    auto coherence = std::make_shared<amdgpu::DeviceCacheCoherence>();
    amdgpu::L2Cache l2a("l2a", coherence);
    amdgpu::L2Cache l2b("l2b", coherence);
    l2a.set_backing_memory(&mem);
    l2b.set_backing_memory(&mem);
    l2a.set_gpu_vm(&mem.gpu_vm());
    l2b.set_gpu_vm(&mem.gpu_vm());
    amdgpu::L1ScalarCache l1(&l2a);
    l1.set_gpu_vm(&mem.gpu_vm());

    std::array<uint8_t, KfdProcess::kPageSize> backing{};
    KfdProcess::PageTable page_table;
    util::DistributedSharedMutex page_table_mutex;
    page_table[kVa >> KfdProcess::kPageShift] = {backing.data(), amdgpu::Mtype::RW};
    mem.register_process(kVmid, &page_table, &page_table_mutex);

    l1.store(kVa + sizeof(uint32_t), /*num_dwords=*/1, &kScalarValue, kVmid);
    EXPECT_EQ(l2b.atomic_rmw(
                  kVa, sizeof(uint32_t),
                  [](uint8_t *storage, uint32_t offset) {
                    uint32_t value = 0;
                    std::memcpy(&value, storage + offset, sizeof(value));
                    ++value;
                    std::memcpy(storage + offset, &value, sizeof(value));
                  },
                  kVmid),
              amdgpu::VmAccessOutcome::Complete);

    {
      std::unique_lock lock(page_table_mutex);
      page_table[kVa >> KfdProcess::kPageShift].mtype = mtype;
    }
    uint32_t ignored = 0;
    l1.load(kVa + 2 * sizeof(uint32_t), /*num_dwords=*/1, &ignored, kVmid);

    EXPECT_EQ(mem.read32(kVa, kVmid), 1u);
    EXPECT_EQ(mem.read32(kVa + sizeof(uint32_t), kVmid), kScalarValue);
    mem.unregister_process(kVmid);
  }
}

TEST(DeviceCacheCoherenceTest, ScalarWriteThroughCannotClobberRemoteAtomic) {
  amdgpu::GpuMemory mem("test_mem");
  auto coherence = std::make_shared<amdgpu::DeviceCacheCoherence>();
  amdgpu::L2Cache scalar_l2("scalar_l2", coherence);
  amdgpu::L2Cache atomic_l2("atomic_l2", coherence);
  amdgpu::L1ScalarCache scalar_l1(&scalar_l2);
  scalar_l2.set_backing_memory(&mem);
  atomic_l2.set_backing_memory(&mem);

  constexpr uint64_t kLine = 0xA000;
  constexpr uint64_t kAtomicAddr = kLine;
  constexpr uint64_t kScalarAddr = kLine + sizeof(uint32_t);
  constexpr uint32_t kScalarValue = 0xA5A5A5A5;
  mem.write32(kAtomicAddr, 0);
  mem.write32(kScalarAddr, 0);

  // The scalar store read-allocates the atomic dword's old value into the same
  // K$ line. The store must update only its target bytes, and the atomic must
  // invalidate the stale clean snapshot.
  scalar_l1.store(kScalarAddr, /*num_dwords=*/1, &kScalarValue);
  EXPECT_EQ(atomic_l2.atomic_rmw(kAtomicAddr, sizeof(uint32_t),
                                 [](uint8_t *line, uint32_t offset) {
                                   uint32_t value = 0;
                                   std::memcpy(&value, line + offset, sizeof(value));
                                   ++value;
                                   std::memcpy(line + offset, &value, sizeof(value));
                                 }),
            amdgpu::VmAccessOutcome::Complete);
  scalar_l1.writeback_all();

  EXPECT_EQ(mem.read32(kAtomicAddr), 1u);
  EXPECT_EQ(mem.read32(kScalarAddr), kScalarValue);
}

TEST(DeviceCacheCoherenceTest, DisjointScalarWriteThroughStoresSurviveRemoteAtomic) {
  amdgpu::GpuMemory mem("test_mem");
  auto coherence = std::make_shared<amdgpu::DeviceCacheCoherence>();
  amdgpu::L2Cache first_scalar_l2("first_scalar_l2", coherence);
  amdgpu::L2Cache second_scalar_l2("second_scalar_l2", coherence);
  amdgpu::L2Cache atomic_l2("atomic_l2", coherence);
  amdgpu::L1ScalarCache first_scalar_l1(&first_scalar_l2);
  amdgpu::L1ScalarCache second_scalar_l1(&second_scalar_l2);
  first_scalar_l2.set_backing_memory(&mem);
  second_scalar_l2.set_backing_memory(&mem);
  atomic_l2.set_backing_memory(&mem);

  constexpr uint64_t kLine = 0xA080;
  constexpr uint64_t kAtomicAddr = kLine;
  constexpr uint64_t kFirstScalarAddr = kLine + sizeof(uint32_t);
  constexpr uint64_t kSecondScalarAddr = kLine + 2 * sizeof(uint32_t);
  constexpr uint32_t kFirstScalarValue = 0x11112222;
  constexpr uint32_t kSecondScalarValue = 0x33334444;
  mem.write32(kAtomicAddr, 0);
  mem.write32(kFirstScalarAddr, 0);
  mem.write32(kSecondScalarAddr, 0);

  // Both K$ instances fill the same old line. Their disjoint write-through
  // stores must merge without either cached snapshot replacing the other.
  first_scalar_l1.store(kFirstScalarAddr, /*num_dwords=*/1, &kFirstScalarValue);
  second_scalar_l1.store(kSecondScalarAddr, /*num_dwords=*/1, &kSecondScalarValue);
  EXPECT_EQ(atomic_l2.atomic_rmw(kAtomicAddr, sizeof(uint32_t),
                                 [](uint8_t *line, uint32_t offset) {
                                   uint32_t value = 0;
                                   std::memcpy(&value, line + offset, sizeof(value));
                                   ++value;
                                   std::memcpy(line + offset, &value, sizeof(value));
                                 }),
            amdgpu::VmAccessOutcome::Complete);
  first_scalar_l1.writeback_all();
  second_scalar_l1.writeback_all();

  EXPECT_EQ(mem.read32(kAtomicAddr), 1u);
  EXPECT_EQ(mem.read32(kFirstScalarAddr), kFirstScalarValue);
  EXPECT_EQ(mem.read32(kSecondScalarAddr), kSecondScalarValue);
}

TEST(DeviceCacheCoherenceTest, RemoteAtomicInvalidatesScalarCachedRead) {
  amdgpu::GpuMemory mem("test_mem");
  auto coherence = std::make_shared<amdgpu::DeviceCacheCoherence>();
  amdgpu::L2Cache scalar_l2("scalar_l2", coherence);
  amdgpu::L2Cache atomic_l2("atomic_l2", coherence);
  amdgpu::L1ScalarCache scalar_l1(&scalar_l2);
  scalar_l2.set_backing_memory(&mem);
  atomic_l2.set_backing_memory(&mem);

  constexpr uint64_t kAddr = 0xA100;
  mem.write32(kAddr, 10);
  uint32_t value = 0;
  scalar_l1.load(kAddr, /*num_dwords=*/1, &value);
  ASSERT_EQ(value, 10u);

  EXPECT_EQ(atomic_l2.atomic_rmw(kAddr, sizeof(uint32_t),
                                 [](uint8_t *line, uint32_t offset) {
                                   uint32_t current = 0;
                                   std::memcpy(&current, line + offset, sizeof(current));
                                   ++current;
                                   std::memcpy(line + offset, &current, sizeof(current));
                                 }),
            amdgpu::VmAccessOutcome::Complete);

  value = 0;
  scalar_l1.load(kAddr, /*num_dwords=*/1, &value);
  EXPECT_EQ(value, 11u);
}

TEST(DeviceCacheCoherenceTest, RemoteAtomicInvalidatesVectorCachedRead) {
  amdgpu::GpuMemory mem("test_mem");
  auto coherence = std::make_shared<amdgpu::DeviceCacheCoherence>();
  amdgpu::L2Cache vector_l2("vector_l2", coherence);
  amdgpu::L2Cache atomic_l2("atomic_l2", coherence);
  amdgpu::L1VectorCache vector_l1(&vector_l2);
  vector_l2.set_backing_memory(&mem);
  atomic_l2.set_backing_memory(&mem);

  constexpr uint64_t kAddr = 0xA200;
  mem.write32(kAddr, 10);
  uint64_t addrs[cdna3::Isa::WF_SIZE] = {};
  addrs[0] = kAddr;
  std::array<uint8_t, cdna3::Isa::WF_SIZE * sizeof(uint32_t)> bytes{};
  auto load_value = [&] {
    bytes.fill(0);
    vector_l1.load(addrs, /*lane_mask=*/1, /*elem_size=*/sizeof(uint32_t),
                   /*num_elems=*/1, bytes.data(), amdgpu::Mtype::RW,
                   /*non_temporal=*/false, /*request_l1_bypass=*/false, cdna3::Isa::WF_SIZE);
    uint32_t value = 0;
    std::memcpy(&value, bytes.data(), sizeof(value));
    return value;
  };
  ASSERT_EQ(load_value(), 10u);

  EXPECT_EQ(atomic_l2.atomic_rmw(kAddr, sizeof(uint32_t),
                                 [](uint8_t *line, uint32_t offset) {
                                   uint32_t current = 0;
                                   std::memcpy(&current, line + offset, sizeof(current));
                                   ++current;
                                   std::memcpy(line + offset, &current, sizeof(current));
                                 }),
            amdgpu::VmAccessOutcome::Complete);

  EXPECT_EQ(load_value(), 11u);
}

TEST(DeviceCacheCoherenceTest, AtomicConsumesScalarWriteThroughTarget) {
  amdgpu::GpuMemory mem("test_mem");
  auto coherence = std::make_shared<amdgpu::DeviceCacheCoherence>();
  amdgpu::L2Cache scalar_l2("scalar_l2", coherence);
  amdgpu::L2Cache atomic_l2("atomic_l2", coherence);
  amdgpu::L1ScalarCache scalar_l1(&scalar_l2);
  scalar_l2.set_backing_memory(&mem);
  atomic_l2.set_backing_memory(&mem);

  constexpr uint64_t kAddr = 0xA300;
  constexpr uint32_t kStoredValue = 40;
  mem.write32(kAddr, 0);
  scalar_l1.store(kAddr, /*num_dwords=*/1, &kStoredValue);

  EXPECT_EQ(atomic_l2.atomic_rmw(kAddr, sizeof(uint32_t),
                                 [](uint8_t *line, uint32_t offset) {
                                   uint32_t current = 0;
                                   std::memcpy(&current, line + offset, sizeof(current));
                                   ++current;
                                   std::memcpy(line + offset, &current, sizeof(current));
                                 }),
            amdgpu::VmAccessOutcome::Complete);

  EXPECT_EQ(mem.read32(kAddr), 41u);
  uint32_t reloaded = 0;
  scalar_l1.load(kAddr, /*num_dwords=*/1, &reloaded);
  EXPECT_EQ(reloaded, 41u);
}

TEST(DeviceCacheCoherenceTest, DestroyedCachesAreRemovedFromRegistry) {
  amdgpu::GpuMemory mem("test_mem");
  auto coherence = std::make_shared<amdgpu::DeviceCacheCoherence>();
  constexpr uint64_t kAddr = 0xA400;

  struct alignas(amdgpu::L2Cache) L2Storage {
    std::byte data[sizeof(amdgpu::L2Cache)];
  };
  struct alignas(amdgpu::L1ScalarCache) ScalarStorage {
    std::byte data[sizeof(amdgpu::L1ScalarCache)];
  };
  struct alignas(amdgpu::L1VectorCache) VectorStorage {
    std::byte data[sizeof(amdgpu::L1VectorCache)];
  };

  auto l2_storage = std::make_unique<L2Storage>();
  auto scalar_storage = std::make_unique<ScalarStorage>();
  auto vector_storage = std::make_unique<VectorStorage>();
  auto *transient_l2 = std::construct_at(reinterpret_cast<amdgpu::L2Cache *>(l2_storage->data),
                                         "transient_l2", coherence);
  auto *transient_scalar = std::construct_at(
      reinterpret_cast<amdgpu::L1ScalarCache *>(scalar_storage->data), transient_l2);
  auto *transient_vector = std::construct_at(
      reinterpret_cast<amdgpu::L1VectorCache *>(vector_storage->data), transient_l2);
  transient_l2->set_backing_memory(&mem);

  constexpr uint32_t kDirty = 7;
  transient_scalar->store(kAddr + sizeof(uint32_t), /*num_dwords=*/1, &kDirty);
  uint64_t addrs[cdna3::Isa::WF_SIZE] = {};
  addrs[0] = kAddr;
  std::array<uint8_t, cdna3::Isa::WF_SIZE * sizeof(uint32_t)> bytes{};
  transient_vector->load(addrs, /*lane_mask=*/1, /*elem_size=*/sizeof(uint32_t),
                         /*num_elems=*/1, bytes.data(), amdgpu::Mtype::RW,
                         /*non_temporal=*/false, /*request_l1_bypass=*/false, cdna3::Isa::WF_SIZE);

  std::destroy_at(transient_vector);
  std::destroy_at(transient_scalar);
  std::destroy_at(transient_l2);
  std::memset(vector_storage->data, 0xA5, sizeof(vector_storage->data));
  std::memset(scalar_storage->data, 0xA5, sizeof(scalar_storage->data));
  std::memset(l2_storage->data, 0xA5, sizeof(l2_storage->data));

  amdgpu::L2Cache survivor("survivor", coherence);
  EXPECT_NE(static_cast<const void *>(&survivor), static_cast<const void *>(transient_l2));
  survivor.set_backing_memory(&mem);
  mem.write32(kAddr, 0);
  EXPECT_EQ(survivor.atomic_rmw(kAddr, sizeof(uint32_t),
                                [](uint8_t *line, uint32_t offset) {
                                  uint32_t value = 0;
                                  std::memcpy(&value, line + offset, sizeof(value));
                                  ++value;
                                  std::memcpy(line + offset, &value, sizeof(value));
                                }),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(mem.read32(kAddr), 1u);
}

TEST(L1VectorCacheTest, UcReadInvalidatesResidentLine) {
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::L1VectorCache l1(&l2);
  l2.set_backing_memory(&mem);

  constexpr uint64_t kAddr = 0x7000;
  constexpr uint32_t kOldValue = 0x11111111;
  constexpr uint32_t kNewValue = 0x22222222;

  uint64_t addrs[64] = {};
  addrs[0] = kAddr;
  std::array<uint8_t, 64 * sizeof(uint32_t)> bytes{};

  mem.write32(kAddr, kOldValue);
  l1.load(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/1, bytes.data(),
          amdgpu::Mtype::RW, /*non_temporal=*/false, /*request_l1_bypass=*/false,
          cdna3::Isa::WF_SIZE);
  uint32_t value = 0;
  std::memcpy(&value, bytes.data(), sizeof(value));
  ASSERT_EQ(value, kOldValue);

  mem.write32(kAddr, kNewValue);
  bytes.fill(0);
  l1.load(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/1, bytes.data(),
          amdgpu::Mtype::UC, /*non_temporal=*/false, /*request_l1_bypass=*/false,
          cdna3::Isa::WF_SIZE);
  std::memcpy(&value, bytes.data(), sizeof(value));
  ASSERT_EQ(value, kNewValue);

  bytes.fill(0);
  l1.load(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/1, bytes.data(),
          amdgpu::Mtype::RW, /*non_temporal=*/false, /*request_l1_bypass=*/false,
          cdna3::Isa::WF_SIZE);
  std::memcpy(&value, bytes.data(), sizeof(value));
  EXPECT_EQ(value, kNewValue);
}

TEST(GpuMemoryTest, BlockAccessSpansSparseFallbackPages) {
  amdgpu::GpuMemory mem("test_mem");
  constexpr uint64_t kAddr = amdgpu::GpuMemory::PAGE_SIZE - 8;
  constexpr std::array<uint8_t, 16> kData = {0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
                                             0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF};

  mem.write_block(kAddr, std::span<const uint8_t>(kData));
  std::array<uint8_t, kData.size()> result{};
  mem.read_block(kAddr, std::span<uint8_t>(result));

  EXPECT_EQ(result, kData);
}

TEST(GpuMemoryTest, BlockAccessSpansMappedPages) {
  test::LegacyGpuMemoryFixture mem("test_mem");
  constexpr uint32_t kVmid = 8;
  constexpr uint64_t kAddr = KfdProcess::kPageSize - 8;
  constexpr std::array<uint8_t, 16> kData = {0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
                                             0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF};

  std::array<uint8_t, KfdProcess::kPageSize> first_page{};
  std::array<uint8_t, KfdProcess::kPageSize> second_page{};
  KfdProcess::PageTable page_table;
  util::DistributedSharedMutex page_table_mutex;
  page_table[0] = {first_page.data(), amdgpu::Mtype::RW};
  page_table[1] = {second_page.data(), amdgpu::Mtype::RW};
  mem.register_process(kVmid, &page_table, &page_table_mutex);

  mem.write_block(kAddr, std::span<const uint8_t>(kData), kVmid);
  std::array<uint8_t, kData.size()> result{};
  mem.read_block(kAddr, std::span<uint8_t>(result), kVmid);

  EXPECT_EQ(result, kData);
}

TEST(GpuMemoryTest, BlockAccessRechecksTranslationAfterSparseFallbackPage) {
  test::LegacyGpuMemoryFixture mem("test_mem");
  constexpr uint32_t kVmid = 9;
  constexpr uint64_t kAddr = KfdProcess::kPageSize - 8;
  constexpr std::array<uint8_t, 16> kReadData = {0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17,
                                                 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27};
  constexpr std::array<uint8_t, 16> kWriteData = {0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37,
                                                  0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47};

  std::array<uint8_t, KfdProcess::kPageSize> second_page{};
  std::ranges::copy(std::span(kReadData).subspan(8), second_page.begin());
  KfdProcess::PageTable page_table;
  util::DistributedSharedMutex page_table_mutex;
  page_table[1] = {second_page.data(), amdgpu::Mtype::RW};
  mem.register_process(kVmid, &page_table, &page_table_mutex);
  for (size_t i = 0; i < 8; ++i) {
    mem.write8(kAddr + i, kReadData[i], kVmid);
  }

  std::array<uint8_t, kReadData.size()> result{};
  mem.read_block(kAddr, std::span<uint8_t>(result), kVmid);
  EXPECT_EQ(result, kReadData);

  mem.write_block(kAddr, std::span<const uint8_t>(kWriteData), kVmid);
  for (size_t i = 0; i < 8; ++i) {
    EXPECT_EQ(mem.read8(kAddr + i, kVmid), kWriteData[i]);
  }
  EXPECT_TRUE(std::ranges::equal(std::span(kWriteData).subspan(8),
                                 std::span(second_page).first(kWriteData.size() - 8)));
}

TEST(GpuMemoryTest, CopyBlockTransfersPageableClientMemoryAcrossPageBoundaries) {
  test::LegacyGpuMemoryFixture mem("test_mem");
  constexpr uint32_t kVmid = 10;
  constexpr uint64_t kGpuAddr = 0x100000 + KfdProcess::kPageSize - 11;
  constexpr size_t kSize = KfdProcess::kPageSize + 37;

  std::array<uint8_t, KfdProcess::kPageSize> first_page{};
  std::array<uint8_t, KfdProcess::kPageSize> second_page{};
  std::array<uint8_t, KfdProcess::kPageSize> third_page{};
  KfdProcess::PageTable page_table;
  util::DistributedSharedMutex page_table_mutex;
  const uint64_t first_page_number = kGpuAddr >> amdgpu::GpuMemory::PAGE_SHIFT;
  page_table[first_page_number] = {first_page.data(), amdgpu::Mtype::RW};
  page_table[first_page_number + 1] = {second_page.data(), amdgpu::Mtype::RW};
  page_table[first_page_number + 2] = {third_page.data(), amdgpu::Mtype::RW};
  mem.register_process(kVmid, &page_table, &page_table_mutex);
  mem.set_process_client_pid(kVmid, getpid());

  std::vector<uint8_t> host_source(kSize + 19);
  auto source = std::span<uint8_t>(host_source).subspan(7, kSize);
  for (size_t i = 0; i < source.size(); ++i) {
    source[i] = static_cast<uint8_t>((i * 37 + 11) & 0xff);
  }

  ASSERT_EQ(
      mem.copy_block(kGpuAddr, reinterpret_cast<uint64_t>(source.data()), source.size(), kVmid),
      amdgpu::CopyOutcome::Complete);
  std::vector<uint8_t> gpu_result(kSize);
  mem.read_block(kGpuAddr, std::span<uint8_t>(gpu_result), kVmid);
  EXPECT_TRUE(std::ranges::equal(source, gpu_result));

  std::vector<uint8_t> host_destination(kSize + 23, 0);
  auto destination = std::span<uint8_t>(host_destination).subspan(13, kSize);
  ASSERT_EQ(mem.copy_block(reinterpret_cast<uint64_t>(destination.data()), kGpuAddr,
                           destination.size(), kVmid),
            amdgpu::CopyOutcome::Complete);
  EXPECT_TRUE(std::ranges::equal(source, destination));
}

TEST(GpuMemoryTest, AuthorizedProcMemAccessesAnonymousTargetMemory) {
  test::LegacyGpuMemoryFixture mem("test_mem");
  constexpr uint32_t kVmid = 11;
  KfdProcess::PageTable page_table;
  util::DistributedSharedMutex page_table_mutex;
  mem.register_process(kVmid, &page_table, &page_table_mutex);

  const int target_mem_fd = ::open("/proc/self/mem", O_RDWR | O_CLOEXEC);
  ASSERT_GE(target_mem_fd, 0);
  mem.set_process_mem_fd(kVmid, target_mem_fd);
  ::close(target_mem_fd);

  std::array<uint8_t, 16> target = {0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
                                    0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF};
  const uint64_t address = reinterpret_cast<uint64_t>(target.data());
  EXPECT_TRUE(mem.is_fetchable(address, kVmid));

  std::array<uint8_t, target.size()> readback{};
  mem.read_block(address, std::span<uint8_t>(readback), kVmid);
  EXPECT_EQ(readback, target);

  std::array<uint8_t, target.size()> replacement{};
  std::ranges::fill(replacement, 0xA5);
  mem.write_block(address, std::span<const uint8_t>(replacement), kVmid);
  EXPECT_EQ(target, replacement);
}

TEST(L1VectorCacheTest, UcDwordx4RoundTripPreservesVectorTransaction) {
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::L1VectorCache l1(&l2);
  l2.set_backing_memory(&mem);

  constexpr uint64_t kAddr = 0x7800;
  constexpr std::array<uint32_t, 4> kLane0 = {0x01234567u, 0x89ABCDEFu, 0x76543210u, 0xFEDCBA98u};
  constexpr std::array<uint32_t, 4> kLane1 = {0x11112222u, 0x33334444u, 0x55556666u, 0x77778888u};
  uint64_t addrs[64] = {};
  addrs[0] = kAddr;
  addrs[1] = kAddr + 0x100;
  std::array<uint8_t, 64 * sizeof(kLane0)> store_bytes{};
  std::memcpy(store_bytes.data(), kLane0.data(), sizeof(kLane0));
  std::memcpy(store_bytes.data() + sizeof(kLane0), kLane1.data(), sizeof(kLane1));

  l1.store(addrs, /*lane_mask=*/0x3, /*elem_size=*/4, /*num_elems=*/4, store_bytes.data(),
           amdgpu::Mtype::UC, /*non_temporal=*/false, cdna3::Isa::WF_SIZE);
  EXPECT_EQ(l1.store_l2_writes(), 2u);
  EXPECT_EQ(l2.backing_write_transactions(), 2u);

  std::array<uint8_t, 64 * sizeof(kLane0)> load_bytes{};
  l1.load(addrs, /*lane_mask=*/0x3, /*elem_size=*/4, /*num_elems=*/4, load_bytes.data(),
          amdgpu::Mtype::UC, /*non_temporal=*/false, /*request_l1_bypass=*/false,
          cdna3::Isa::WF_SIZE);
  EXPECT_EQ(l2.backing_read_transactions(), 2u);
  EXPECT_EQ(std::memcmp(load_bytes.data(), kLane0.data(), sizeof(kLane0)), 0);
  EXPECT_EQ(std::memcmp(load_bytes.data() + sizeof(kLane0), kLane1.data(), sizeof(kLane1)), 0);
}

TEST(L1VectorCacheTest, ScratchDwordCrossesInterleaveBoundary) {
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::L1VectorCache l1(&l2);
  l2.set_backing_memory(&mem);

  constexpr uint64_t kAddr = 0x7A01;
  constexpr uint32_t kScratchStride = 64 * sizeof(uint32_t);
  constexpr uint32_t kInitialValue = 0x55443322;
  constexpr uint32_t kStoredValue = 0x87654321;
  mem.write8(kAddr, 0x22);
  mem.write8(kAddr + 1, 0x33);
  mem.write8(kAddr + 2, 0x44);
  mem.write8((kAddr & ~uint64_t{3}) + kScratchStride, 0x55);

  uint64_t addrs[64] = {};
  addrs[0] = kAddr;
  std::array<uint8_t, 64 * sizeof(uint32_t)> bytes{};
  l1.load(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/1, bytes.data(),
          amdgpu::Mtype::UC, /*non_temporal=*/false, /*request_l1_bypass=*/false,
          cdna3::Isa::WF_SIZE, /*vmid=*/0, kScratchStride);
  uint32_t value = 0;
  std::memcpy(&value, bytes.data(), sizeof(value));
  EXPECT_EQ(value, kInitialValue);

  std::memcpy(bytes.data(), &kStoredValue, sizeof(kStoredValue));
  l1.store(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/1, bytes.data(),
           amdgpu::Mtype::UC, /*non_temporal=*/false, cdna3::Isa::WF_SIZE, /*vmid=*/0,
           kScratchStride);
  EXPECT_EQ(mem.read8(kAddr), 0x21);
  EXPECT_EQ(mem.read8(kAddr + 1), 0x43);
  EXPECT_EQ(mem.read8(kAddr + 2), 0x65);
  EXPECT_EQ(mem.read8((kAddr & ~uint64_t{3}) + kScratchStride), 0x87);
}

TEST(L1VectorCacheTest, SwizzlePostAddressOffsetsDoNotShiftDwordBoundaries) {
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::L1VectorCache l1(&l2);
  l2.set_backing_memory(&mem);

  constexpr uint32_t kSwizzleStride = 64 * sizeof(uint32_t);
  constexpr std::array<uint32_t, 2> kInitial = {0x55443322, 0xDDCCBBAA};
  constexpr std::array<uint32_t, 2> kStored = {0x87654321, 0xFEDCBA98};
  for (uint32_t post_swizzle_offset : {1u, 2u, 3u}) {
    const uint64_t addr = 0x7A00 + post_swizzle_offset * 0x400 + post_swizzle_offset;
    mem.write32(addr, kInitial[0]);
    mem.write32(addr + kSwizzleStride, kInitial[1]);

    uint64_t addrs[64] = {};
    addrs[0] = addr;
    std::array<uint8_t, 64 * sizeof(kInitial)> bytes{};
    l1.load(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/2, bytes.data(),
            amdgpu::Mtype::UC, /*non_temporal=*/false, /*request_l1_bypass=*/false,
            cdna3::Isa::WF_SIZE, /*vmid=*/0, kSwizzleStride, post_swizzle_offset);
    std::array<uint32_t, 2> loaded{};
    std::memcpy(loaded.data(), bytes.data(), sizeof(loaded));
    EXPECT_EQ(loaded, kInitial) << "post-swizzle offset " << post_swizzle_offset;

    std::memcpy(bytes.data(), kStored.data(), sizeof(kStored));
    l1.store(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/2, bytes.data(),
             amdgpu::Mtype::UC, /*non_temporal=*/false, cdna3::Isa::WF_SIZE, /*vmid=*/0,
             kSwizzleStride, post_swizzle_offset);
    EXPECT_EQ(mem.read32(addr), kStored[0]) << "post-swizzle offset " << post_swizzle_offset;
    EXPECT_EQ(mem.read32(addr + kSwizzleStride), kStored[1])
        << "post-swizzle offset " << post_swizzle_offset;
  }
}

TEST(L1VectorCacheTest, PartialElementMasksSkipMaskedLoads) {
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::L1VectorCache l1(&l2);
  l2.set_backing_memory(&mem);

  constexpr uint64_t kAddr = 0x7880;
  constexpr std::array<uint32_t, 4> kLane0 = {0x101u, 0x102u, 0x103u, 0x104u};
  constexpr std::array<uint32_t, 4> kLane1 = {0x201u, 0x202u, 0x203u, 0x204u};
  for (uint32_t elem = 0; elem < 4; ++elem) {
    mem.write32(kAddr + elem * sizeof(uint32_t), kLane0[elem]);
    mem.write32(kAddr + 0x40 + elem * sizeof(uint32_t), kLane1[elem]);
  }

  uint64_t addrs[64] = {};
  addrs[0] = kAddr;
  addrs[1] = kAddr + 0x40;
  constexpr std::array<uint64_t, 4> kElementMasks = {0x3, 0x1, 0x1, 0x0};
  std::array<uint8_t, 64 * 4 * sizeof(uint32_t)> bytes{};
  l1.load(addrs, /*lane_mask=*/0x3, /*elem_size=*/4, /*num_elems=*/4, bytes.data(),
          amdgpu::Mtype::UC, /*non_temporal=*/false, /*request_l1_bypass=*/false,
          cdna3::Isa::WF_SIZE, /*vmid=*/0, /*addr_stride=*/0, /*addr_base_offset=*/0,
          kElementMasks);

  std::array<uint32_t, 4> lane0{};
  std::array<uint32_t, 4> lane1{};
  std::memcpy(lane0.data(), bytes.data(), sizeof(lane0));
  std::memcpy(lane1.data(), bytes.data() + sizeof(lane0), sizeof(lane1));
  EXPECT_EQ(lane0, (std::array<uint32_t, 4>{0x101u, 0x102u, 0x103u, 0u}));
  EXPECT_EQ(lane1, (std::array<uint32_t, 4>{0x201u, 0u, 0u, 0u}));
}

TEST(L1VectorCacheTest, PartialElementMasksDropSkippedStores) {
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::L1VectorCache l1(&l2);
  l2.set_backing_memory(&mem);

  constexpr uint64_t kAddr = 0x78c0;
  constexpr std::array<uint32_t, 4> kInitial = {0xA0u, 0xA1u, 0xA2u, 0xA3u};
  constexpr std::array<uint32_t, 4> kStored = {0xB0u, 0xB1u, 0xB2u, 0xB3u};
  for (uint32_t elem = 0; elem < 4; ++elem) {
    mem.write32(kAddr + elem * sizeof(uint32_t), kInitial[elem]);
  }

  uint64_t addrs[64] = {};
  addrs[0] = kAddr;
  std::array<uint8_t, 64 * sizeof(kStored)> bytes{};
  std::memcpy(bytes.data(), kStored.data(), sizeof(kStored));
  constexpr std::array<uint64_t, 4> kElementMasks = {0x1, 0x1, 0x0, 0x0};
  l1.store(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/4, bytes.data(),
           amdgpu::Mtype::UC, /*non_temporal=*/false, cdna3::Isa::WF_SIZE, /*vmid=*/0,
           /*addr_stride=*/0, /*addr_base_offset=*/0, kElementMasks);

  EXPECT_EQ(mem.read32(kAddr), kStored[0]);
  EXPECT_EQ(mem.read32(kAddr + 4), kStored[1]);
  EXPECT_EQ(mem.read32(kAddr + 8), kInitial[2]);
  EXPECT_EQ(mem.read32(kAddr + 12), kInitial[3]);
}

TEST(L1VectorCacheTest, PartialElementMasksCoalesceFullyValidLanes) {
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::L1VectorCache l1(&l2);
  l2.set_backing_memory(&mem);

  constexpr uint64_t kAddr = 0x78e0;
  constexpr std::array<uint32_t, 4> kLane0 = {0x101u, 0x102u, 0x103u, 0x104u};
  constexpr std::array<uint32_t, 4> kLane1 = {0x201u, 0x202u, 0x203u, 0x204u};
  constexpr std::array<uint32_t, 4> kLane2 = {0x301u, 0x302u, 0x303u, 0x304u};
  uint64_t addrs[64] = {};
  addrs[0] = kAddr;
  addrs[1] = kAddr + sizeof(kLane0);
  addrs[2] = kAddr + 2 * sizeof(kLane0);
  std::array<uint8_t, 64 * sizeof(kLane0)> store_bytes{};
  std::memcpy(store_bytes.data(), kLane0.data(), sizeof(kLane0));
  std::memcpy(store_bytes.data() + sizeof(kLane0), kLane1.data(), sizeof(kLane1));
  std::memcpy(store_bytes.data() + 2 * sizeof(kLane0), kLane2.data(), sizeof(kLane2));
  constexpr std::array<uint64_t, 4> kElementMasks = {0x7, 0x7, 0x3, 0x3};

  l1.store(addrs, /*lane_mask=*/0x7, /*elem_size=*/4, /*num_elems=*/4, store_bytes.data(),
           amdgpu::Mtype::UC, /*non_temporal=*/false, cdna3::Isa::WF_SIZE, /*vmid=*/0,
           /*addr_stride=*/0, /*addr_base_offset=*/0, kElementMasks);
  EXPECT_EQ(l1.store_l2_writes(), 3u);
  EXPECT_EQ(l2.backing_write_transactions(), 3u);
  EXPECT_EQ(mem.read32(kAddr + 0), kLane0[0]);
  EXPECT_EQ(mem.read32(kAddr + 4), kLane0[1]);
  EXPECT_EQ(mem.read32(kAddr + 8), kLane0[2]);
  EXPECT_EQ(mem.read32(kAddr + 12), kLane0[3]);
  EXPECT_EQ(mem.read32(kAddr + 16), kLane1[0]);
  EXPECT_EQ(mem.read32(kAddr + 20), kLane1[1]);
  EXPECT_EQ(mem.read32(kAddr + 24), kLane1[2]);
  EXPECT_EQ(mem.read32(kAddr + 28), kLane1[3]);
  EXPECT_EQ(mem.read32(kAddr + 32), kLane2[0]);
  EXPECT_EQ(mem.read32(kAddr + 36), kLane2[1]);
  EXPECT_EQ(mem.read32(kAddr + 40), 0u);
  EXPECT_EQ(mem.read32(kAddr + 44), 0u);

  std::array<uint8_t, 64 * sizeof(kLane0)> load_bytes{};
  l1.load(addrs, /*lane_mask=*/0x7, /*elem_size=*/4, /*num_elems=*/4, load_bytes.data(),
          amdgpu::Mtype::UC, /*non_temporal=*/false, /*request_l1_bypass=*/false,
          cdna3::Isa::WF_SIZE, /*vmid=*/0, /*addr_stride=*/0, /*addr_base_offset=*/0,
          kElementMasks);
  EXPECT_EQ(l2.backing_read_transactions(), 3u);
  EXPECT_EQ(std::memcmp(load_bytes.data(), kLane0.data(), sizeof(kLane0)), 0);
  EXPECT_EQ(std::memcmp(load_bytes.data() + sizeof(kLane0), kLane1.data(), sizeof(kLane1)), 0);
  std::array<uint32_t, 4> loaded_lane2{};
  std::memcpy(loaded_lane2.data(), load_bytes.data() + 2 * sizeof(kLane0), sizeof(loaded_lane2));
  EXPECT_EQ(loaded_lane2, (std::array<uint32_t, 4>{kLane2[0], kLane2[1], 0u, 0u}));
}

TEST(L1VectorCacheTest, UcDwordx4CoalescesAdjacentLanes) {
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::L1VectorCache l1(&l2);
  l2.set_backing_memory(&mem);

  constexpr uint64_t kAddr = 0x7900;
  constexpr std::array<uint32_t, 4> kLane0 = {0x01234567u, 0x89ABCDEFu, 0x76543210u, 0xFEDCBA98u};
  constexpr std::array<uint32_t, 4> kLane1 = {0x11112222u, 0x33334444u, 0x55556666u, 0x77778888u};
  uint64_t addrs[64] = {};
  addrs[0] = kAddr;
  addrs[1] = kAddr + sizeof(kLane0);
  std::array<uint8_t, 64 * sizeof(kLane0)> store_bytes{};
  std::memcpy(store_bytes.data(), kLane0.data(), sizeof(kLane0));
  std::memcpy(store_bytes.data() + sizeof(kLane0), kLane1.data(), sizeof(kLane1));

  l1.store(addrs, /*lane_mask=*/0x3, /*elem_size=*/4, /*num_elems=*/4, store_bytes.data(),
           amdgpu::Mtype::UC, /*non_temporal=*/false, cdna3::Isa::WF_SIZE);
  EXPECT_EQ(l1.store_l2_writes(), 1u);
  EXPECT_EQ(l2.backing_write_transactions(), 1u);

  std::array<uint8_t, 64 * sizeof(kLane0)> load_bytes{};
  l1.load(addrs, /*lane_mask=*/0x3, /*elem_size=*/4, /*num_elems=*/4, load_bytes.data(),
          amdgpu::Mtype::UC, /*non_temporal=*/false, /*request_l1_bypass=*/false,
          cdna3::Isa::WF_SIZE);
  EXPECT_EQ(l2.backing_read_transactions(), 1u);
  EXPECT_EQ(std::memcmp(load_bytes.data(), kLane0.data(), sizeof(kLane0)), 0);
  EXPECT_EQ(std::memcmp(load_bytes.data() + sizeof(kLane0), kLane1.data(), sizeof(kLane1)), 0);
}

TEST(L1VectorCacheTest, UcWriteInvalidatesResidentLine) {
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::L1VectorCache l1(&l2);
  l2.set_backing_memory(&mem);

  constexpr uint64_t kAddr = 0x8000;
  constexpr uint32_t kOldValue = 0x11111111;
  constexpr uint32_t kNewValue = 0x22222222;

  uint64_t addrs[64] = {};
  addrs[0] = kAddr;
  std::array<uint8_t, 64 * sizeof(uint32_t)> bytes{};

  mem.write32(kAddr, kOldValue);
  l1.load(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/1, bytes.data(),
          amdgpu::Mtype::RW, /*non_temporal=*/false, /*request_l1_bypass=*/false,
          cdna3::Isa::WF_SIZE);
  uint32_t value = 0;
  std::memcpy(&value, bytes.data(), sizeof(value));
  ASSERT_EQ(value, kOldValue);

  std::array<uint8_t, 64 * sizeof(uint32_t)> store_bytes{};
  std::memcpy(store_bytes.data(), &kNewValue, sizeof(kNewValue));
  l1.store(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/1, store_bytes.data(),
           amdgpu::Mtype::UC, /*non_temporal=*/false, cdna3::Isa::WF_SIZE);

  bytes.fill(0);
  l1.load(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/1, bytes.data(),
          amdgpu::Mtype::RW, /*non_temporal=*/false, /*request_l1_bypass=*/false,
          cdna3::Isa::WF_SIZE);
  std::memcpy(&value, bytes.data(), sizeof(value));
  EXPECT_EQ(value, kNewValue);
}

TEST(L1VectorCacheTest, NonTemporalReadInvalidatesResidentLine) {
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::L1VectorCache l1(&l2);
  l2.set_backing_memory(&mem);

  constexpr uint64_t kAddr = 0x8100;
  constexpr uint32_t kOldValue = 0x11111111;
  constexpr uint32_t kNewValue = 0x22222222;

  uint64_t addrs[64] = {};
  addrs[0] = kAddr;
  std::array<uint8_t, 64 * sizeof(uint32_t)> bytes{};

  mem.write32(kAddr, kOldValue);
  l1.load(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/1, bytes.data(),
          amdgpu::Mtype::RW, /*non_temporal=*/false, /*request_l1_bypass=*/false,
          cdna3::Isa::WF_SIZE);
  uint32_t value = 0;
  std::memcpy(&value, bytes.data(), sizeof(value));
  ASSERT_EQ(value, kOldValue);

  l2.write(kAddr, reinterpret_cast<const uint8_t *>(&kNewValue), sizeof(kNewValue),
           amdgpu::Mtype::RW);

  bytes.fill(0);
  l1.load(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/1, bytes.data(),
          amdgpu::Mtype::RW, /*non_temporal=*/true, /*request_l1_bypass=*/false,
          cdna3::Isa::WF_SIZE);
  std::memcpy(&value, bytes.data(), sizeof(value));
  ASSERT_EQ(value, kNewValue);

  bytes.fill(0);
  l1.load(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/1, bytes.data(),
          amdgpu::Mtype::RW, /*non_temporal=*/false, /*request_l1_bypass=*/false,
          cdna3::Isa::WF_SIZE);
  std::memcpy(&value, bytes.data(), sizeof(value));
  EXPECT_EQ(value, kNewValue);
}

TEST(L1VectorCacheTest, L1BypassReadInvalidatesResidentLine) {
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::L1VectorCache l1(&l2);
  l2.set_backing_memory(&mem);

  constexpr uint64_t kAddr = 0x8200;
  constexpr uint32_t kOldValue = 0x11111111;
  constexpr uint32_t kNewValue = 0x22222222;

  uint64_t addrs[64] = {};
  addrs[0] = kAddr;
  std::array<uint8_t, 64 * sizeof(uint32_t)> bytes{};

  mem.write32(kAddr, kOldValue);
  l1.load(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/1, bytes.data(),
          amdgpu::Mtype::RW, /*non_temporal=*/false, /*request_l1_bypass=*/false,
          cdna3::Isa::WF_SIZE);
  uint32_t value = 0;
  std::memcpy(&value, bytes.data(), sizeof(value));
  ASSERT_EQ(value, kOldValue);

  l2.write(kAddr, reinterpret_cast<const uint8_t *>(&kNewValue), sizeof(kNewValue),
           amdgpu::Mtype::RW);

  bytes.fill(0);
  l1.load(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/1, bytes.data(),
          amdgpu::Mtype::RW, /*non_temporal=*/false, /*request_l1_bypass=*/true,
          cdna3::Isa::WF_SIZE);
  std::memcpy(&value, bytes.data(), sizeof(value));
  ASSERT_EQ(value, kNewValue);

  bytes.fill(0);
  l1.load(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/1, bytes.data(),
          amdgpu::Mtype::RW, /*non_temporal=*/false, /*request_l1_bypass=*/false,
          cdna3::Isa::WF_SIZE);
  std::memcpy(&value, bytes.data(), sizeof(value));
  EXPECT_EQ(value, kNewValue);
}

TEST(L1VectorCacheTest, NonTemporalWriteInvalidatesResidentLine) {
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::L1VectorCache l1(&l2);
  l2.set_backing_memory(&mem);

  constexpr uint64_t kAddr = 0x8300;
  constexpr uint32_t kOldValue = 0x11111111;
  constexpr uint32_t kNewValue = 0x22222222;

  uint64_t addrs[64] = {};
  addrs[0] = kAddr;
  std::array<uint8_t, 64 * sizeof(uint32_t)> bytes{};

  mem.write32(kAddr, kOldValue);
  l1.load(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/1, bytes.data(),
          amdgpu::Mtype::RW, /*non_temporal=*/false, /*request_l1_bypass=*/false,
          cdna3::Isa::WF_SIZE);
  uint32_t value = 0;
  std::memcpy(&value, bytes.data(), sizeof(value));
  ASSERT_EQ(value, kOldValue);

  std::array<uint8_t, 64 * sizeof(uint32_t)> store_bytes{};
  std::memcpy(store_bytes.data(), &kNewValue, sizeof(kNewValue));
  l1.store(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/1, store_bytes.data(),
           amdgpu::Mtype::RW, /*non_temporal=*/true, cdna3::Isa::WF_SIZE);

  bytes.fill(0);
  l1.load(addrs, /*lane_mask=*/0x1, /*elem_size=*/4, /*num_elems=*/1, bytes.data(),
          amdgpu::Mtype::RW, /*non_temporal=*/false, /*request_l1_bypass=*/false,
          cdna3::Isa::WF_SIZE);
  std::memcpy(&value, bytes.data(), sizeof(value));
  EXPECT_EQ(value, kNewValue);
}

// ---------------------------------------------------------------------------
// CU factory tests — verify all 9 ISAs can be instantiated
// ---------------------------------------------------------------------------

class CuFactoryTest : public ::testing::TestWithParam<rocjitsu::IsaFamily> {};

TEST_P(CuFactoryTest, CreatesSuccessfully) {
  auto arch = GetParam();
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = arch;
  cfg.num_wf_slots = 2;
  cfg.sgprs_per_wf = 102;
  cfg.vgprs_per_wf = 256;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create("test_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);
  EXPECT_EQ(cu->arch(), arch);
}

TEST_P(CuFactoryTest, ActivityQueriesTrackOverlappingPauseReasonsAndSlotReuse) {
  amdgpu::GpuMemory memory("activity_memory");
  amdgpu::L2Cache l2("activity_l2");
  amdgpu::ComputeUnitCore::Config config{};
  config.arch = GetParam();
  config.num_wf_slots = 2;
  config.sgprs_per_wf = 106;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("activity_cu", config, &memory, &l2);
  ASSERT_NE(cu, nullptr);
  EXPECT_FALSE(cu->has_active_wfs());
  EXPECT_FALSE(cu->has_runnable_wfs());
  auto launch = [&] { return cu->dispatch_wf(0, 0, config.sgprs_per_wf, config.vgprs_per_wf); };
  auto *first = launch();
  ASSERT_NE(first, nullptr);
  EXPECT_TRUE(cu->has_active_wfs());
  EXPECT_TRUE(cu->has_runnable_wfs());
  first->set_debug_halted(true);
  EXPECT_TRUE(cu->has_active_wfs());
  EXPECT_FALSE(cu->has_runnable_wfs());
  auto *second = launch();
  ASSERT_NE(second, nullptr);
  EXPECT_TRUE(cu->has_runnable_wfs());

  // Clearing one pause reason cannot make a wave runnable while another holds
  // it. Repeated assignments must not change the aggregate a second time.
  for (uint32_t mask = 0; mask < 8; ++mask) {
    SCOPED_TRACE(mask);
    for (unsigned repeat = 0; repeat < 2; ++repeat) {
      second->set_debug_halted(mask & 1);
      second->set_debug_suspended(mask & 2);
      second->set_runtime_suspended(mask & 4);
      EXPECT_TRUE(cu->has_active_wfs());
      EXPECT_EQ(cu->has_runnable_wfs(), mask == 0);
    }
  }
  second->set_debug_halted(false);
  second->set_debug_suspended(false);
  second->set_runtime_suspended(false);
  const auto saved = second->debug_stop_state();
  second->debug_trap(1);
  EXPECT_FALSE(cu->has_runnable_wfs());
  second->restore_debug_stop_state(saved);
  EXPECT_TRUE(cu->has_runnable_wfs());
  second->set_state(amdgpu::WfState::VM_RETRY);
  EXPECT_TRUE(cu->has_runnable_wfs());
  second->set_state(amdgpu::WfState::WAITCNT);
  EXPECT_TRUE(cu->has_runnable_wfs());
  second->halt();
  EXPECT_TRUE(cu->has_active_wfs());
  EXPECT_FALSE(cu->has_runnable_wfs());
  first->halt();
  EXPECT_FALSE(cu->has_active_wfs());
  EXPECT_FALSE(cu->has_runnable_wfs());
  first = launch();
  ASSERT_NE(first, nullptr);
  EXPECT_TRUE(cu->has_active_wfs());
  EXPECT_TRUE(cu->has_runnable_wfs());
  first->halt();
  EXPECT_FALSE(cu->has_active_wfs());
  EXPECT_FALSE(cu->has_runnable_wfs());
}

TEST_P(CuFactoryTest, WorkgroupAdmissionTracksResidentSlotsAcrossFailureAndReuse) {
  amdgpu::GpuMemory memory("admission_memory");
  amdgpu::L2Cache l2("admission_l2");
  amdgpu::ComputeUnitCore::Config config{};
  config.arch = GetParam();
  config.num_wf_slots = 4;
  config.sgprs_per_wf = 106;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 60;
  auto cu = amdgpu::ComputeUnitCore::create("admission_cu", config, &memory, &l2);
  ASSERT_NE(cu, nullptr);
  const auto capacity = [&](uint32_t free) {
    for (uint32_t count = 0; count <= config.num_wf_slots + 1; ++count) {
      EXPECT_EQ(cu->can_accept_workgroup(count), count <= free) << count;
    }
  };
  capacity(4);
  // Rejected creation, SGPR allocation, and VGPR allocation leave an idle slot.
  EXPECT_EQ(cu->dispatch_wf_at(1, 0, 0, 106, 32, 1), nullptr);
  EXPECT_EQ(cu->dispatch_wf_at(1, 0, 0, 0, 32), nullptr);
  EXPECT_EQ(cu->dispatch_wf_at(1, 0, 0, 106, 0), nullptr);
  capacity(4);
  // A restored nonzero slot can coexist with untouched holes.
  auto *last = cu->dispatch_wf_at(3, 7, 0, 106, 32);
  ASSERT_NE(last, nullptr);
  last->set_dispatch_id(11);
  capacity(3);
  for (const auto state : {amdgpu::WfState::WAITCNT, amdgpu::WfState::VM_RETRY,
                           amdgpu::WfState::ENDING, amdgpu::WfState::RUNNING}) {
    last->set_state(state);
    capacity(3);
  }
  last->set_debug_halted(true);
  last->set_debug_suspended(true);
  last->set_runtime_suspended(true);
  capacity(3);
  auto *first = cu->dispatch_wf(8, 0, 106, 32);
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->wf_id(), 0u);
  first->set_dispatch_id(12);
  capacity(2);
  cu->abort_workgroup(11, 7);
  capacity(3);
  cu->free_wavefront_resources(*last);
  capacity(3);
  cu->abort_dispatch(12);
  capacity(4);
  for (uint32_t slot = 0; slot < config.num_wf_slots; ++slot) {
    auto *wave = cu->dispatch_wf(20 + slot, 0, 106, 32);
    ASSERT_NE(wave, nullptr);
    EXPECT_EQ(wave->wf_id(), slot);
    capacity(config.num_wf_slots - slot - 1);
  }
  EXPECT_EQ(cu->dispatch_wf(30, 0, 106, 32), nullptr);
  for (uint32_t slot = 0; slot < config.num_wf_slots; ++slot) {
    cu->wf(slot)->halt();
    capacity(slot + 1);
  }
  EXPECT_FALSE(cu->can_accept_workgroup(1, 60 * 1024 + 1));
  EXPECT_TRUE(cu->can_accept_workgroup(4, 60 * 1024));
}

TEST_P(CuFactoryTest, WorkgroupWaveReservationReportsTheClaimedSlotsInOrder) {
  amdgpu::GpuMemory memory("reservation_memory");
  amdgpu::L2Cache l2("reservation_l2");
  amdgpu::ComputeUnitCore::Config config{};
  config.arch = GetParam();
  config.num_wf_slots = 4;
  config.sgprs_per_wf = 106;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("reservation_cu", config, &memory, &l2);
  ASSERT_NE(cu, nullptr);
  auto *resident = cu->dispatch_wf_at(1, 0, 0, 106, 32);
  ASSERT_NE(resident, nullptr);
  resident->set_debug_halted(true);
  std::vector<uint32_t> observed;
  cu->set_wave_reservation_handler([&](const auto &wf) { observed.push_back(wf.wf_id()); });

  // The scratch prefix excludes slot 3. Only release the successfully
  // reserved prefix after this incomplete placement.
  cu->set_scratch_slots_per_cu(3);
  std::array<amdgpu::Wavefront *, 3> waves{};
  ASSERT_EQ(cu->dispatch_wfs(waves, 1, 0, 106, 32, 0, 3), 2u);
  ASSERT_EQ(observed, (std::vector<uint32_t>{0, 2}));
  EXPECT_EQ(waves[2], nullptr);
  cu->free_wavefront_resources(*waves[0]);
  cu->free_wavefront_resources(*waves[1]);
  EXPECT_TRUE(cu->has_active_wfs());
  EXPECT_FALSE(cu->has_runnable_wfs());

  observed.clear();
  ASSERT_EQ(cu->dispatch_wfs(waves, 2, 0, 106, 32, 0, UINT32_MAX), 3u);
  ASSERT_EQ(observed, (std::vector<uint32_t>{0, 2, 3}));
  for (size_t i = 0; i < waves.size(); ++i) {
    EXPECT_EQ(waves[i]->wf_id(), observed[i]);
    cu->free_wavefront_resources(*waves[i]);
  }
  cu->free_wavefront_resources(*resident);
  EXPECT_FALSE(cu->has_active_wfs());
}

TEST_P(CuFactoryTest, WorkgroupAdmissionRetainsScratchPrefixAndScoreboardBounds) {
  amdgpu::GpuMemory memory("scratch_admission_memory");
  amdgpu::L2Cache l2("scratch_admission_l2");
  amdgpu::ComputeUnitCore::Config config{};
  config.arch = GetParam();
  config.num_wf_slots = 4;
  config.sgprs_per_wf = 106;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("scratch_admission_cu", config, &memory, &l2);
  ASSERT_NE(cu, nullptr);
  cu->set_scratch_slots_per_cu(1);
  EXPECT_TRUE(cu->can_accept_workgroup(4));
  EXPECT_TRUE(cu->can_accept_workgroup(1, 0, 1));
  EXPECT_FALSE(cu->can_accept_workgroup(2, 0, 1));
  auto *first = cu->dispatch_wf(0, 0, 106, 32);
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->wf_id(), 0u);
  EXPECT_TRUE(cu->can_accept_workgroup(3));
  EXPECT_FALSE(cu->can_accept_workgroup(1, 0, 1));
  first->halt();
  // Keep a paused resident above the scratch prefix while the lower slot
  // retires and is reused. The resident count alone cannot locate this hole.
  auto *upper = cu->dispatch_wf_at(1, 1, 0, 106, 32, 0);
  ASSERT_NE(upper, nullptr);
  upper->set_debug_halted(true);
  ASSERT_EQ(cu->dispatch_wf(2, 0, 106, 32, 0, 1), first);
  EXPECT_EQ(cu->dispatch_wf(3, 0, 106, 32, 0, 1), nullptr);
  first->halt();
  ASSERT_EQ(cu->dispatch_wf(4, 0, 106, 32, 0, 1), first);
  first->halt();
  upper->halt();

  // Even UINT32_MAX is an exclusive physical scoreboard bound.
  cu->set_shader_engine_location(0, UINT32_MAX - 1);
  EXPECT_TRUE(cu->can_accept_workgroup(1));
  EXPECT_FALSE(cu->can_accept_workgroup(2));
  first = cu->dispatch_wf(1, 0, 106, 32);
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->wf_id(), 0u);
  EXPECT_FALSE(cu->can_accept_workgroup(1));
  EXPECT_EQ(cu->dispatch_wf(2, 0, 106, 32), nullptr);
  first->halt();
  cu->set_shader_engine_location(0, UINT32_MAX);
  EXPECT_FALSE(cu->can_accept_workgroup(1));
  cu->set_shader_engine_location(0, 0);
  EXPECT_TRUE(cu->can_accept_workgroup(4));
}

TEST_P(CuFactoryTest, LdsContentsSurviveWorkgroupAllocationReuse) {
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = GetParam();
  cfg.num_wf_slots = 2;
  cfg.sgprs_per_wf = 102;
  cfg.vgprs_per_wf = 256;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("test_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  // The physical allocation unit can be larger than the encoded LDS size unit.
  uint32_t second_base = 512;
  switch (GetParam()) {
  case rocjitsu::IsaFamily::Rdna2:
  case rocjitsu::IsaFamily::Rdna3:
  case rocjitsu::IsaFamily::Rdna3_5:
  case rocjitsu::IsaFamily::Rdna4:
    second_base = 1024;
    break;
  case rocjitsu::IsaFamily::Cdna4:
    second_base = 1280;
    break;
  case rocjitsu::IsaFamily::Cdna5:
    second_base = 2048;
    break;
  default:
    break;
  }
  ASSERT_EQ(cu->allocate_lds(257), 0u);
  cu->lds().write32(0, 0x12345678u);
  cu->lds().write32(second_base - 4, 0xAABBCCDDu);
  ASSERT_EQ(cu->allocate_lds(256), second_base);
  cu->lds().write32(second_base, 0x87654321u);
  cu->maybe_reset_lds_alloc();
  ASSERT_EQ(cu->allocate_lds(second_base + 256), 0u);
  EXPECT_EQ(cu->lds().read32(0), 0x12345678u);
  EXPECT_EQ(cu->lds().read32(second_base - 4), 0xAABBCCDDu);
  EXPECT_EQ(cu->lds().read32(second_base), 0x87654321u);
}

TEST(CuFactoryTest, CdnaAccVgprsDoNotAliasNextWaveSlot) {
  for (rocjitsu::IsaFamily arch :
       {rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(::testing::Message() << "arch=" << static_cast<int>(arch));
    amdgpu::GpuMemory mem("test_mem");
    amdgpu::L2Cache l2("test_l2");

    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 2;
    cfg.sgprs_per_wf = 104;
    cfg.vgprs_per_wf = 256;
    cfg.lds_size_kb = 64;

    auto cu = amdgpu::ComputeUnitCore::create("test_cu", cfg, &mem, &l2);
    ASSERT_NE(cu, nullptr);

    auto *wf0 = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
    ASSERT_NE(wf0, nullptr);
    auto *wf1 = cu->dispatch_wf(1, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
    ASSERT_NE(wf1, nullptr);

    const uint32_t wf0_acc0 = wf0->vgpr_alloc().base + amdgpu::ACC_VGPR_OFFSET;
    const uint32_t wf0_acc_last = wf0_acc0 + kCdnaAccVgprsPerWf - 1;
    const uint32_t wf1_v0 = wf1->vgpr_alloc().base;
    EXPECT_NE(wf0_acc0, wf1_v0);
    EXPECT_LT(wf0_acc_last, wf1_v0);

    cu->write_vgpr(wf0_acc0, 0, 0xA55A0001u);
    cu->write_vgpr(wf0_acc_last, 0, 0xDEADBEEFu);
    cu->write_vgpr(wf1_v0, 0, 0x5AA50002u);

    EXPECT_EQ(cu->read_vgpr(wf0_acc0, 0), 0xA55A0001u);
    EXPECT_EQ(cu->read_vgpr(wf0_acc_last, 0), 0xDEADBEEFu);
    EXPECT_EQ(cu->read_vgpr(wf1_v0, 0), 0x5AA50002u);
  }
}

TEST(CuFactoryTest, CdnaAccVgprsAreClearedOnRedispatch) {
  for (rocjitsu::IsaFamily arch :
       {rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(::testing::Message() << "arch=" << static_cast<int>(arch));
    amdgpu::GpuMemory mem("test_mem");
    amdgpu::L2Cache l2("test_l2");

    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = 104;
    cfg.vgprs_per_wf = 256;
    cfg.lds_size_kb = 64;

    auto cu = amdgpu::ComputeUnitCore::create("test_cu", cfg, &mem, &l2);
    ASSERT_NE(cu, nullptr);

    auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
    ASSERT_NE(wf, nullptr);
    const uint32_t acc0 = wf->vgpr_alloc().base + amdgpu::ACC_VGPR_OFFSET;
    const uint32_t acc_last = acc0 + kCdnaAccVgprsPerWf - 1;
    cu->write_vgpr(acc0, 0, 0xFFFFFFFFu);
    cu->write_vgpr(acc_last, 0, 0xDEADBEEFu);
    wf->set_status_raw(0xFFFFFFFFu);

    wf->halt();
    wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
    ASSERT_NE(wf, nullptr);
    EXPECT_EQ(wf->status_raw(), 0u);

    EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base + amdgpu::ACC_VGPR_OFFSET, 0), 0u);
    EXPECT_EQ(
        cu->read_vgpr(wf->vgpr_alloc().base + amdgpu::ACC_VGPR_OFFSET + kCdnaAccVgprsPerWf - 1, 0),
        0u);
  }
}

INSTANTIATE_TEST_SUITE_P(AllIsas, CuFactoryTest,
                         ::testing::Values(rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                                           rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4,
                                           rocjitsu::IsaFamily::Cdna5, rocjitsu::IsaFamily::Rdna1,
                                           rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3,
                                           rocjitsu::IsaFamily::Rdna3_5,
                                           rocjitsu::IsaFamily::Rdna4));

// ---------------------------------------------------------------------------
// DPP permutation tests
// ---------------------------------------------------------------------------

TEST(DppPermuteTest, QuadPerm) {
  using namespace amdgpu::dpp;
  // quad_perm(1,0,3,2) = swap pairs within each quad
  // Encoding: lane0->1, lane1->0, lane2->3, lane3->2
  // = (1 << 0) | (0 << 2) | (3 << 4) | (2 << 6) = 0xB1
  bool oob = false;
  EXPECT_EQ(dpp_permute(0xB1, 0, 64, oob), 1);
  EXPECT_FALSE(oob);
  EXPECT_EQ(dpp_permute(0xB1, 1, 64, oob), 0);
  EXPECT_FALSE(oob);
  EXPECT_EQ(dpp_permute(0xB1, 2, 64, oob), 3);
  EXPECT_FALSE(oob);
  EXPECT_EQ(dpp_permute(0xB1, 3, 64, oob), 2);
  EXPECT_FALSE(oob);
  // Quad boundary: lane 4 starts a new quad, same permutation.
  EXPECT_EQ(dpp_permute(0xB1, 4, 64, oob), 5);
  EXPECT_FALSE(oob);
  EXPECT_EQ(dpp_permute(0xB1, 5, 64, oob), 4);
  EXPECT_FALSE(oob);
}

TEST(DppPermuteTest, ScopedOperandDelegateRestoresPreviousDelegate) {
  Operand source(32, 1);
  uint32_t first_data[1] = {0x11111111u};
  uint32_t second_data[1] = {0x22222222u};
  DppOperand first(source, first_data, 1);
  DppOperand second(source, second_data, 1);

  {
    ScopedOperandDelegate first_binding(source, &first);
    EXPECT_EQ(source.delegate(), &first);
    {
      ScopedOperandDelegate second_binding(source, &second);
      EXPECT_EQ(source.delegate(), &second);
    }
    EXPECT_EQ(source.delegate(), &first);
  }
  EXPECT_EQ(source.delegate(), nullptr);
}

TEST(DppPermuteTest, RowShr1) {
  using namespace amdgpu::dpp;
  bool oob = false;
  // row_shr 1 = 0x111: data shifts right, so lane K reads from lane K-1.
  EXPECT_EQ(dpp_permute(0x111, 1, 64, oob), 0);
  EXPECT_FALSE(oob);
  EXPECT_EQ(dpp_permute(0x111, 15, 64, oob), 14);
  EXPECT_FALSE(oob);
  // Lane 0 (first in row) goes OOB (no lane -1).
  oob = false;
  dpp_permute(0x111, 0, 64, oob);
  EXPECT_TRUE(oob);
}

TEST(DppPermuteTest, RowShl1) {
  using namespace amdgpu::dpp;
  bool oob = false;
  // row_shl 1 = 0x101: data shifts left, so lane K reads from lane K+1.
  EXPECT_EQ(dpp_permute(0x101, 0, 64, oob), 1);
  EXPECT_FALSE(oob);
  EXPECT_EQ(dpp_permute(0x101, 14, 64, oob), 15);
  EXPECT_FALSE(oob);
  // Lane 15 (last in row) goes OOB (no lane 16 in this row).
  oob = false;
  dpp_permute(0x101, 15, 64, oob);
  EXPECT_TRUE(oob);
}

TEST(DppPermuteTest, RowRor1) {
  using namespace amdgpu::dpp;
  bool oob = false;
  // row_ror 1 = 0x121: lane K reads from lane K-1, wrapping within the row.
  EXPECT_EQ(dpp_permute(0x121, 0, 64, oob), 15);
  EXPECT_FALSE(oob);
  EXPECT_EQ(dpp_permute(0x121, 1, 64, oob), 0);
  EXPECT_FALSE(oob);
  EXPECT_EQ(dpp_permute(0x121, 16, 64, oob), 31);
  EXPECT_FALSE(oob);
}

TEST(DppPermuteTest, WaveShiftAndRotate) {
  using namespace amdgpu::dpp;
  bool oob = false;

  EXPECT_EQ(dpp_permute(WF_SHL1, 0, 64, oob), 1);
  EXPECT_FALSE(oob);
  oob = false;
  dpp_permute(WF_SHL1, 63, 64, oob);
  EXPECT_TRUE(oob);

  oob = false;
  EXPECT_EQ(dpp_permute(WF_ROL1, 0, 64, oob), 1);
  EXPECT_FALSE(oob);
  EXPECT_EQ(dpp_permute(WF_ROL1, 63, 64, oob), 0);
  EXPECT_FALSE(oob);
  EXPECT_EQ(dpp_permute(WF_ROL1, 31, 32, oob), 0);
  EXPECT_FALSE(oob);

  EXPECT_EQ(dpp_permute(WF_SRL1, 1, 64, oob), 0);
  EXPECT_FALSE(oob);
  oob = false;
  dpp_permute(WF_SRL1, 0, 64, oob);
  EXPECT_TRUE(oob);

  oob = false;
  EXPECT_EQ(dpp_permute(WF_ROR1, 0, 64, oob), 63);
  EXPECT_FALSE(oob);
  EXPECT_EQ(dpp_permute(WF_ROR1, 1, 64, oob), 0);
  EXPECT_FALSE(oob);
}

TEST(DppPermuteTest, RowMirrors) {
  using namespace amdgpu::dpp;
  bool oob = false;
  // row_mirror = 0x140: reverse lane order within a row.
  EXPECT_EQ(dpp_permute(0x140, 0, 64, oob), 15);
  EXPECT_EQ(dpp_permute(0x140, 15, 64, oob), 0);
  EXPECT_EQ(dpp_permute(0x140, 7, 64, oob), 8);
  // Second row.
  EXPECT_EQ(dpp_permute(0x140, 16, 64, oob), 31);

  // row_half_mirror = 0x141: reverse lane order within each 8-lane half-row.
  EXPECT_EQ(dpp_permute(0x141, 0, 64, oob), 7);
  EXPECT_EQ(dpp_permute(0x141, 7, 64, oob), 0);
  EXPECT_EQ(dpp_permute(0x141, 8, 64, oob), 15);
  EXPECT_EQ(dpp_permute(0x141, 16, 64, oob), 23);
}

TEST(DppPermuteTest, RowShareAndXmask) {
  using namespace amdgpu::dpp;
  bool oob = false;
  // row_share with lane_sel=1 = 0x151: every lane in a row reads row lane 1.
  EXPECT_EQ(dpp_permute(0x151, 0, 64, oob), 1);
  EXPECT_EQ(dpp_permute(0x151, 15, 64, oob), 1);
  EXPECT_EQ(dpp_permute(0x151, 16, 64, oob), 17);
  EXPECT_EQ(dpp_permute(0x151, 31, 64, oob), 17);

  // row_xmask with mask=1 = 0x161: XOR lane offset with 1 (swap adjacent pairs).
  EXPECT_EQ(dpp_permute(0x161, 0, 64, oob), 1);
  EXPECT_EQ(dpp_permute(0x161, 1, 64, oob), 0);
  EXPECT_EQ(dpp_permute(0x161, 2, 64, oob), 3);
  EXPECT_EQ(dpp_permute(0x161, 3, 64, oob), 2);
  EXPECT_EQ(dpp_permute(0x161, 16, 64, oob), 17);
  EXPECT_EQ(dpp_permute(0x161, 17, 64, oob), 16);
}

TEST(DppPermuteTest, OutOfBoundsClassificationMatchesLaneMapping) {
  using namespace amdgpu::dpp;
  for (uint32_t control = 0; control <= ROW_XMASK_MAX; ++control) {
    if (!dpp_ctrl_is_valid(control, true, true, true)) {
      continue;
    }
    bool any_oob = false;
    for (int lane = 0; lane < 64; ++lane) {
      bool oob = false;
      dpp_permute(control, lane, 64, oob);
      any_oob |= oob;
    }
    EXPECT_EQ(dpp_ctrl_produces_oob(control), any_oob) << "control=" << control;
  }
}

TEST(DppPermuteTest, RowBroadcasts) {
  using namespace amdgpu::dpp;
  bool oob = false;

  EXPECT_EQ(dpp_permute(ROW_BCAST15, 16, 64, oob), 15);
  EXPECT_FALSE(oob);
  EXPECT_EQ(dpp_permute(ROW_BCAST15, 31, 64, oob), 15);
  EXPECT_FALSE(oob);
  EXPECT_EQ(dpp_permute(ROW_BCAST15, 32, 64, oob), 31);
  EXPECT_FALSE(oob);
  EXPECT_EQ(dpp_permute(ROW_BCAST15, 47, 64, oob), 31);
  EXPECT_FALSE(oob);
  EXPECT_EQ(dpp_permute(ROW_BCAST15, 48, 64, oob), 47);
  EXPECT_FALSE(oob);
  EXPECT_EQ(dpp_permute(ROW_BCAST15, 63, 64, oob), 47);
  EXPECT_FALSE(oob);

  oob = false;
  EXPECT_EQ(dpp_permute(ROW_BCAST15, 15, 64, oob), 15);
  EXPECT_FALSE(oob);

  oob = false;
  EXPECT_EQ(dpp_permute(ROW_BCAST31, 32, 64, oob), 31);
  EXPECT_FALSE(oob);
  EXPECT_EQ(dpp_permute(ROW_BCAST31, 63, 64, oob), 31);
  EXPECT_FALSE(oob);

  oob = false;
  EXPECT_EQ(dpp_permute(ROW_BCAST31, 31, 64, oob), 31);
  EXPECT_FALSE(oob);
}

TEST(DppPermuteTest, Dpp8SelectsWithinGroupsOfEight) {
  using namespace amdgpu::dpp;
  const uint32_t lane_sel = (7u << 0u) | (0u << 3u) | (3u << 6u) | (2u << 9u) | (5u << 12u) |
                            (4u << 15u) | (1u << 18u) | (6u << 21u);

  EXPECT_EQ(dpp8_src_lane(0, lane_sel), 7u);
  EXPECT_EQ(dpp8_src_lane(1, lane_sel), 0u);
  EXPECT_EQ(dpp8_src_lane(6, lane_sel), 1u);
  EXPECT_EQ(dpp8_src_lane(7, lane_sel), 6u);
  EXPECT_EQ(dpp8_src_lane(8, lane_sel), 15u);
  EXPECT_EQ(dpp8_src_lane(15, lane_sel), 14u);
}

TEST(DppPermuteTest, True16SourceByteMaskFollowsOpSel) {
  EXPECT_EQ(rocjitsu::amdgpu::true16_source_byte_mask(/*opsel=*/0b0000, /*source_index=*/0),
            ExecutionPlugin::kLowHalfByteMask);
  EXPECT_EQ(rocjitsu::amdgpu::true16_source_byte_mask(/*opsel=*/0b0001, /*source_index=*/0),
            ExecutionPlugin::kHighHalfByteMask);
  EXPECT_EQ(rocjitsu::amdgpu::true16_source_byte_mask(/*opsel=*/0b0000, /*source_index=*/1),
            ExecutionPlugin::kLowHalfByteMask);
  EXPECT_EQ(rocjitsu::amdgpu::true16_source_byte_mask(/*opsel=*/0b0010, /*source_index=*/1),
            ExecutionPlugin::kHighHalfByteMask);
}

TEST(DppPermuteTest, SharedFullWavePlansMatchComputedPlansForEveryControl) {
  using namespace amdgpu::dpp;
  for (uint32_t width : {32u, 64u}) {
    const uint64_t full = util::mask<uint64_t>(width);
    for (uint32_t ctrl = 0; ctrl < 512; ++ctrl) {
      for (bool bound : {false, true}) {
        // Row and bank masks filter destinations only; they must not select another plan.
        for (auto [rows, banks] : {std::pair{15u, 15u}, std::pair{10u, 15u}, std::pair{5u, 9u}}) {
          // Full and partial waves; some masks also have bits beyond a wave32's lanes.
          for (uint64_t exec :
               {full, ~uint64_t{0}, full & uint64_t{0x5555555555555555},
                uint64_t{0x5ac2a5c33ca55aeb}, uint64_t{0x8000000100008001}, uint64_t{0}}) {
            for (bool fi : {false, true}) {
              // Compare instructions suppress, rather than zero, an inactive source's write.
              for (bool inactive_uses_bound : {false, true}) {
                SCOPED_TRACE(testing::Message()
                             << "width=" << width << " ctrl=" << ctrl << " bound=" << bound
                             << " rows=" << rows << " banks=" << banks << " exec=" << exec
                             << " fi=" << fi << " inactive_uses_bound=" << inactive_uses_bound);
                const auto expected = compute_dpp_plan(width, ctrl, rows, banks, bound, fi, exec,
                                                       inactive_uses_bound);
                const auto plan =
                    make_dpp_plan(width, ctrl, rows, banks, bound, fi, exec, inactive_uses_bound);
                EXPECT_EQ(plan.source_lanes, expected.source_lanes);
                EXPECT_EQ(plan.physical_read_dest_mask, expected.physical_read_dest_mask);
                EXPECT_EQ(plan.physical_source_mask, expected.physical_source_mask);
                EXPECT_EQ(plan.zero_source_mask, expected.zero_source_mask);
                EXPECT_EQ(plan.source_write_mask, expected.source_write_mask);
                EXPECT_EQ(plan.row_bank_mask, expected.row_bank_mask);
                // Only a full wave may take the row-copy shortcut.
                const bool row_copy =
                    (exec & full) == full && bound && ctrl >= ROW_SHR1 && ctrl <= ROW_SHR_MAX;
                EXPECT_EQ(plan.full_row_shift_right, row_copy ? ctrl - ROW_SHR1 + 1 : 0u);
              }
            }
          }
        }
      }
    }
  }
}

TEST(DppPermuteTest, SharedFullWavePlansFillOnFirstUseFromConcurrentThreads) {
  using namespace amdgpu::dpp;
  // Each thread meets some keys empty, some being filled and some ready.
  std::atomic<uint32_t> mismatches{0};
  std::vector<std::thread> threads;
  for (uint32_t thread = 0; thread < 8; ++thread) {
    threads.emplace_back([thread, &mismatches] {
      for (uint32_t pass = 0; pass < 2; ++pass) {
        for (uint32_t step = 0; step < 512; ++step) {
          const uint32_t ctrl = thread % 2 ? step : 511 - step;
          for (uint32_t width : {32u, 64u}) {
            for (bool bound : {false, true}) {
              const auto expected = compute_dpp_plan(width, ctrl, 15, 15, bound, 0, ~0ULL, false);
              const auto plan = make_dpp_plan(width, ctrl, 15, 15, bound, 0, ~0ULL, false);
              if (plan.source_lanes != expected.source_lanes ||
                  plan.physical_read_dest_mask != expected.physical_read_dest_mask ||
                  plan.physical_source_mask != expected.physical_source_mask ||
                  plan.zero_source_mask != expected.zero_source_mask ||
                  plan.source_write_mask != expected.source_write_mask ||
                  plan.row_bank_mask != expected.row_bank_mask) {
                ++mismatches;
              }
            }
          }
        }
      }
    });
  }
  for (std::thread &thread : threads) {
    thread.join();
  }
  EXPECT_EQ(mismatches.load(), 0u);
}

TEST(DppPermuteTest, PhysicalSourceMaskMatchesSourcesOfRequestedDestinations) {
  using namespace amdgpu::dpp;
  const auto expect_sources = [](const DppPlan &plan, uint32_t width) {
    // Full, partial and empty requests, including bits beyond a wave32's lanes.
    for (uint64_t destinations :
         {~uint64_t{0}, plan.physical_read_dest_mask, uint64_t{0x9d86b4f0ac375e61},
          uint64_t{0xffff0000ffff0000}, uint64_t{0}}) {
      uint64_t expected = 0;
      for (uint32_t lane = 0; lane < width; ++lane) {
        if (destinations & plan.physical_read_dest_mask & (uint64_t{1} << lane)) {
          expected |= uint64_t{1} << plan.source_lanes[lane];
        }
      }
      EXPECT_EQ(dpp_physical_source_mask(plan, destinations, width), expected)
          << "destinations=" << destinations;
    }
  };
  for (uint32_t width : {32u, 64u}) {
    const uint64_t full = util::mask<uint64_t>(width);
    for (uint32_t ctrl = 0; ctrl < 512; ++ctrl) {
      for (bool bound : {false, true}) {
        for (uint64_t exec : {full, full & uint64_t{0x5555555555555555}, uint64_t{0x8421}}) {
          for (bool fi : {false, true}) {
            SCOPED_TRACE(testing::Message() << "width=" << width << " ctrl=" << ctrl << " bound="
                                            << bound << " exec=" << exec << " fi=" << fi);
            expect_sources(make_dpp_plan(width, ctrl, 15, 15, bound, fi, exec, false), width);
          }
        }
      }
    }
    for (uint32_t lane_sel : {0u, 0x00fac688u, 0x00053977u, 0x00ffffffu}) {
      for (uint64_t exec : {full, uint64_t{0x8421}}) {
        for (bool fi : {false, true}) {
          SCOPED_TRACE(testing::Message() << "dpp8 width=" << width << " lane_sel=" << lane_sel
                                          << " exec=" << exec << " fi=" << fi);
          expect_sources(make_dpp8_plan(width, lane_sel, fi, exec), width);
        }
      }
    }
  }
}

TEST(DppPermuteTest, RowBankMaskMatchesPerLaneMasking) {
  using namespace amdgpu::dpp;
  for (uint32_t width : {16u, 32u, 64u}) {
    for (uint32_t rows = 0; rows < 16; ++rows) {
      for (uint32_t banks = 0; banks < 16; ++banks) {
        uint64_t expected = 0;
        for (uint32_t lane = 0; lane < width; ++lane) {
          if (!dpp_lane_masked(static_cast<int>(lane), rows, banks)) {
            expected |= uint64_t{1} << lane;
          }
        }
        EXPECT_EQ(dpp_row_bank_mask(width, rows, banks), expected)
            << "width=" << width << " rows=" << rows << " banks=" << banks;
      }
    }
  }
}

TEST(DppPermuteTest, AccessPlanTracksSelectedSources) {
  using namespace amdgpu::dpp;
  constexpr uint64_t kAllLanesActive = ~0ULL;
  const auto plan = make_dpp_plan(64, ROW_SHR1, 0xE, 0xD, /*bound_ctrl=*/1, /*fi=*/1,
                                  kAllLanesActive, /*inactive_uses_bound_ctrl=*/false);

  EXPECT_EQ(plan.source_lanes[1], 0);
  EXPECT_EQ(plan.source_lanes[5], 4);
  EXPECT_EQ(plan.source_lanes[17], 16);
  EXPECT_NE(plan.zero_source_mask & 1u, 0u);
  EXPECT_NE(plan.physical_read_dest_mask & (uint64_t{1} << 5), 0u);
  EXPECT_EQ(plan.row_bank_mask & (uint64_t{1} << 5), 0u);
  EXPECT_EQ(dpp_physical_source_mask(plan, kAllLanesActive, 64) & (uint64_t{1} << 4),
            uint64_t{1} << 4);
}

TEST(DppPermuteTest, FetchInactiveControlsInactiveSourceReads) {
  using namespace amdgpu::dpp;
  constexpr uint64_t kLane0Inactive = ~1ULL;

  const auto dpp_fi0 = make_dpp_plan(64, ROW_SHR1, 0xF, 0xF, /*bound_ctrl=*/1, /*fi=*/0,
                                     kLane0Inactive, /*inactive_uses_bound_ctrl=*/false);
  EXPECT_NE(dpp_fi0.zero_source_mask & (uint64_t{1} << 1), 0u);
  EXPECT_EQ(dpp_fi0.physical_read_dest_mask & (uint64_t{1} << 1), 0u);

  const auto dpp_fi1 = make_dpp_plan(64, ROW_SHR1, 0xF, 0xF, /*bound_ctrl=*/1, /*fi=*/1,
                                     kLane0Inactive, /*inactive_uses_bound_ctrl=*/false);
  EXPECT_EQ(dpp_fi1.source_lanes[1], 0);
  EXPECT_NE(dpp_fi1.physical_read_dest_mask & (uint64_t{1} << 1), 0u);

  constexpr uint32_t kAllLanesSelectLane0 = 0;
  const auto dpp8_fi0 = make_dpp8_plan(32, kAllLanesSelectLane0, /*fi=*/0, kLane0Inactive);
  EXPECT_NE(dpp8_fi0.zero_source_mask & (uint64_t{1} << 1), 0u);

  const auto dpp8_fi1 = make_dpp8_plan(32, kAllLanesSelectLane0, /*fi=*/1, kLane0Inactive);
  EXPECT_EQ(dpp8_fi1.source_lanes[1], 0);
  EXPECT_NE(dpp8_fi1.physical_read_dest_mask & (uint64_t{1} << 1), 0u);

  EXPECT_EQ(src_dpp8_fi(amdgpu::SRC_DPP8_FI_0), 0u);
  EXPECT_EQ(src_dpp8_fi(amdgpu::SRC_DPP8_FI_1), 1u);
}

TEST(DppPermuteTest, RejectsReservedDpp16Controls) {
  EXPECT_TRUE(amdgpu::dpp::dpp_ctrl_is_valid(0x00u, false, false, false));
  EXPECT_TRUE(amdgpu::dpp::dpp_ctrl_is_valid(amdgpu::dpp::ROW_SHR1, false, false, false));
  EXPECT_TRUE(amdgpu::dpp::dpp_ctrl_is_valid(amdgpu::dpp::ROW_SELECT_MAX, false, false, false));
  EXPECT_FALSE(amdgpu::dpp::dpp_ctrl_is_valid(0x100u, true, true, true));
  EXPECT_FALSE(amdgpu::dpp::dpp_ctrl_is_valid(0x110u, true, true, true));
  EXPECT_FALSE(amdgpu::dpp::dpp_ctrl_is_valid(0x131u, true, true, true));
  EXPECT_FALSE(amdgpu::dpp::dpp_ctrl_is_valid(0x144u, true, true, true));
  EXPECT_FALSE(amdgpu::dpp::dpp_ctrl_is_valid(amdgpu::dpp::WF_ROR1, false, true, false));
  EXPECT_TRUE(amdgpu::dpp::dpp_ctrl_is_valid(amdgpu::dpp::WF_ROR1, true, false, false));
  EXPECT_FALSE(amdgpu::dpp::dpp_ctrl_is_valid(amdgpu::dpp::ROW_BCAST15, true, false, false));
  EXPECT_TRUE(amdgpu::dpp::dpp_ctrl_is_valid(amdgpu::dpp::ROW_BCAST15, false, true, false));
  EXPECT_FALSE(amdgpu::dpp::dpp_ctrl_is_valid(amdgpu::dpp::ROW_XMASK_BASE, false, false, false));
  EXPECT_TRUE(amdgpu::dpp::dpp_ctrl_is_valid(amdgpu::dpp::ROW_XMASK_BASE, false, false, true));
}

TEST(DppPermuteTest, WriteMaskHonorsBoundCtrlAndBroadcastValidity) {
  using namespace amdgpu::dpp;

  // The public DPP16 field descriptions make out-of-range selection a
  // BOUND_CTRL decision for either FI value. FI only changes whether an
  // in-range inactive source lane may be fetched.
  for (uint32_t fi : {0u, 1u}) {
    uint64_t oob_mask = dpp_source_write_mask(64, ROW_SHR1, 0, fi, ~0ULL, true);
    EXPECT_EQ(oob_mask & 1u, 0u) << "FI=" << fi;
    oob_mask = dpp_source_write_mask(64, ROW_SHR1, 1, fi, ~0ULL, true);
    EXPECT_NE(oob_mask & 1u, 0u) << "FI=" << fi;
  }

  uint64_t mask = dpp_source_write_mask(64, ROW_SHR1, 0, 1, ~0ULL, false);
  EXPECT_EQ(mask & 0x3, 0x2u);
  mask = dpp_source_write_mask(64, ROW_SHR1, 1, 1, ~0ULL, false);
  EXPECT_EQ(mask, ~0ULL);

  mask = dpp_source_write_mask(64, ROW_BCAST15, 0, 1, ~0ULL, false);
  EXPECT_EQ(mask, ~0ULL);
  mask = dpp_source_write_mask(64, ROW_BCAST31, 0, 1, ~0ULL, false);
  EXPECT_EQ(mask, ~0ULL);

  EXPECT_EQ(dpp_row_bank_mask(64, 0xD, 0xF), 0xFFFFFFFF0000FFFFULL);
  EXPECT_EQ(dpp_row_bank_mask(64, 0xF, 0xD), 0xFF0FFF0FFF0FFF0FULL);
}

TEST(DppPermuteTest, SourceWriteMaskAppliesBoundCtrlToInactiveSourcesWhenRequested) {
  using namespace amdgpu::dpp;

  constexpr uint64_t kLane0Inactive = ~1ULL;
  uint64_t legacy = dpp_source_write_mask(32, ROW_SHR1, 0, 0, kLane0Inactive, false);
  uint64_t modern = dpp_source_write_mask(32, ROW_SHR1, 0, 0, kLane0Inactive, true);
  EXPECT_NE(legacy & (1ULL << 1), 0u);
  EXPECT_EQ(modern & (1ULL << 1), 0u);

  modern = dpp_source_write_mask(32, ROW_SHR1, 1, 0, kLane0Inactive, true);
  EXPECT_EQ(modern, 0xFFFFFFFFULL);
}

TEST(DppPermuteTest, CompareResultZerosMaskedInactiveAndInvalidSourceLanes) {
  using namespace amdgpu::dpp;

  constexpr uint64_t kOldExec = 0xFFFFFDFFULL;
  constexpr uint64_t kRowBank = 0x0000FF0FULL;
  constexpr uint64_t kSourceWrites = ~uint64_t{0x9};
  constexpr uint64_t kNewResult = (1ULL << 1) | (1ULL << 9);
  // Lane 1 is newly true. Lane 9 is also supplied as true, but is inactive and
  // must be cleared by the helper itself. Lanes 0 and 3 are also zero because
  // their source writes are suppressed; compare results never preserve them.
  EXPECT_EQ(dpp_compare_result(kNewResult, kOldExec, kRowBank, kSourceWrites), 0x2u);
}

struct Cdna1DppTraits {
  static constexpr const char *name = "cdna1";
  static constexpr rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Cdna1;
  static constexpr uint16_t vopc_opcode = cdna1::kVCmpEqU32Vopc;
  static const IsaExecutionBackend &backend() { return cdna1::execution_backend(); }
  using MachineInst = cdna1::MachineInst;
  using Vop1VopDppMachineInst = cdna1::Vop1VopDppMachineInst;
  using Vop1DppTestMachineInst = cdna1::Vop1VopDppMachineInst;
  using VMovB32Vop1 = cdna1::VMovB32Vop1;
  using VCmpEqU32Vopc = cdna1::VCmpEqU32Vopc;
  using VCmpxEqU32Vopc = cdna1::VCmpxEqU32Vopc;
};

struct Cdna2DppTraits {
  static constexpr const char *name = "cdna2";
  static constexpr rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Cdna2;
  static constexpr uint16_t vopc_opcode = cdna2::kVCmpEqU32Vopc;
  static const IsaExecutionBackend &backend() { return cdna2::execution_backend(); }
  using MachineInst = cdna2::MachineInst;
  using Vop1VopDppMachineInst = cdna2::Vop1VopDppMachineInst;
  using Vop1DppTestMachineInst = cdna2::Vop1VopDppMachineInst;
  using VMovB32Vop1 = cdna2::VMovB32Vop1;
  using VCvtF64I32Vop1 = cdna2::VCvtF64I32Vop1;
  using VCmpEqU32Vopc = cdna2::VCmpEqU32Vopc;
  using VCmpxEqU32Vopc = cdna2::VCmpxEqU32Vopc;
};

struct Cdna3DppTraits {
  static constexpr const char *name = "cdna3";
  static constexpr rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Cdna3;
  static constexpr uint16_t vopc_opcode = cdna3::kVCmpEqU32Vopc;
  static const IsaExecutionBackend &backend() { return cdna3::execution_backend(); }
  using MachineInst = cdna3::MachineInst;
  using Vop1VopDppMachineInst = cdna3::Vop1VopDppMachineInst;
  using Vop1DppTestMachineInst = cdna3::Vop1VopDppMachineInst;
  using VMovB32Vop1 = cdna3::VMovB32Vop1;
  using VCvtF64I32Vop1 = cdna3::VCvtF64I32Vop1;
  using VCmpEqU32Vopc = cdna3::VCmpEqU32Vopc;
  using VCmpxEqU32Vopc = cdna3::VCmpxEqU32Vopc;
};

struct Cdna4DppTraits {
  static constexpr const char *name = "cdna4";
  static constexpr rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Cdna4;
  static constexpr uint16_t vopc_opcode = cdna4::kVCmpEqU32Vopc;
  static const IsaExecutionBackend &backend() { return cdna4::execution_backend(); }
  static constexpr uint32_t wf_size = 64;
  using MachineInst = cdna4::MachineInst;
  using Vop1VopDppMachineInst = cdna4::Vop1VopDppMachineInst;
  using Vop2DppCarryMachineInst = cdna4::Vop2VopDppMachineInst;
  using Vop1DppTestMachineInst = cdna4::Vop1VopDppMachineInst;
  using Vop1Dpp64MachineInst = cdna4::Vop1VopDppMachineInst;
  using VMovB32Vop1 = cdna4::VMovB32Vop1;
  using VMovB64Vop1 = cdna4::VMovB64Vop1;
  using Vop2DppCarryInst = cdna4::VAddCoU32Vop2;
  using VCmpEqU32Vopc = cdna4::VCmpEqU32Vopc;
  using VCmpxEqU32Vopc = cdna4::VCmpxEqU32Vopc;
  static constexpr bool dpp_carry_has_fi = false;
  static constexpr bool dpp_carry_has_carry_in = false;
};

struct Rdna1DppTraits {
  static constexpr const char *name = "rdna1";
  static constexpr rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Rdna1;
  static constexpr uint16_t vopc_opcode = rdna1::kVCmpEqU32Vopc;
  static const IsaExecutionBackend &backend() { return rdna1::execution_backend(); }
  static constexpr bool inactive_uses_bound_ctrl = true;
  using MachineInst = rdna1::MachineInst;
  using VopcMachineInst = rdna1::VopcMachineInst;
  using VopcVopSdwaSdstEncMachineInst = rdna1::VopcVopSdwaSdstEncMachineInst;
  using Vop1VopDpp16MachineInst = rdna1::Vop1VopDpp16MachineInst;
  using Vop1DppTestMachineInst = rdna1::Vop1VopDpp16MachineInst;
  using Vop1VopDpp8MachineInst = rdna1::Vop1VopDpp8MachineInst;
  using VMovB32Vop1 = rdna1::VMovB32Vop1;
  using VCmpEqU32Vopc = rdna1::VCmpEqU32Vopc;
  using VCmpxEqU32Vopc = rdna1::VCmpxEqU32Vopc;
  static constexpr uint32_t vcmp_eq_u32_op = rdna1::kVCmpEqU32Vopc;
  static constexpr uint32_t vopc_encoding = rdna1::encoding::kVopc >> 2;
};

struct Rdna2DppTraits {
  static constexpr const char *name = "rdna2";
  static constexpr rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Rdna2;
  static constexpr uint16_t vopc_opcode = rdna2::kVCmpEqU32Vopc;
  static const IsaExecutionBackend &backend() { return rdna2::execution_backend(); }
  static constexpr bool inactive_uses_bound_ctrl = true;
  using MachineInst = rdna2::MachineInst;
  using VopcMachineInst = rdna2::VopcMachineInst;
  using VopcVopSdwaSdstEncMachineInst = rdna2::VopcVopSdwaSdstEncMachineInst;
  using Vop1VopDpp16MachineInst = rdna2::Vop1VopDpp16MachineInst;
  using Vop1DppTestMachineInst = rdna2::Vop1VopDpp16MachineInst;
  using Vop1VopDpp8MachineInst = rdna2::Vop1VopDpp8MachineInst;
  using VMovB32Vop1 = rdna2::VMovB32Vop1;
  using VCmpEqU32Vopc = rdna2::VCmpEqU32Vopc;
  using VCmpxEqU32Vopc = rdna2::VCmpxEqU32Vopc;
  static constexpr uint32_t vcmp_eq_u32_op = rdna2::kVCmpEqU32Vopc;
  static constexpr uint32_t vopc_encoding = rdna2::encoding::kVopc >> 2;
};

struct Rdna4DppTraits {
  static constexpr const char *name = "rdna4";
  static constexpr rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Rdna4;
  static const IsaExecutionBackend &backend() { return rdna4::execution_backend(); }
  static constexpr uint32_t wf_size = 32;
  static constexpr bool inactive_uses_bound_ctrl = true;
  using MachineInst = rdna4::MachineInst;
  using VopcMachineInst = rdna4::VopcMachineInst;
  using Vop1VopDpp16MachineInst = rdna4::Vop1VopDpp16MachineInst;
  using Vop2DppCarryMachineInst = rdna4::Vop2VopDpp16MachineInst;
  using Vop1DppTestMachineInst = rdna4::Vop1VopDpp16MachineInst;
  using Vop1VopDpp8MachineInst = rdna4::Vop1VopDpp8MachineInst;
  using VopcVopDpp16MachineInst = rdna4::VopcVopDpp16MachineInst;
  using Vop3VopDpp16MachineInst = rdna4::Vop3VopDpp16MachineInst;
  using Vop3pVopDpp16MachineInst = rdna4::Vop3pVopDpp16MachineInst;
  using Vop3SdstEncVopDpp16MachineInst = rdna4::Vop3SdstEncVopDpp16MachineInst;
  using VMovB32Vop1 = rdna4::VMovB32Vop1;
  using Vop2DppCarryInst = rdna4::VAddCoCiU32Vop2;
  using VCmpEqU32Vopc = rdna4::VCmpEqU32Vopc;
  using VCmpxEqU32Vopc = rdna4::VCmpxEqU32Vopc;
  using VCmpEqU32Vop3 = rdna4::VCmpEqU32Vop3;
  using VCmpxEqU32Vop3 = rdna4::VCmpxEqU32Vop3;
  using VFmaMixF32Vop3p = rdna4::VFmaMixF32Vop3p;
  using VAddCoCiU32Vop3SdstEnc = rdna4::VAddCoCiU32Vop3SdstEnc;
  using VSubCoU32Vop3SdstEnc = rdna4::VSubCoU32Vop3SdstEnc;
  using VSubrevCoU32Vop3SdstEnc = rdna4::VSubrevCoU32Vop3SdstEnc;
  static constexpr bool dpp_carry_has_fi = true;
  static constexpr bool dpp_carry_has_carry_in = true;
  static void set_aligned_vop3p_opsel(Vop3pVopDpp16MachineInst &raw) {
    raw.opsel = 0;
    raw.opsel_hi = 0x3;
    raw.opsel_hi_2 = 1;
  }
};

struct Rdna3DppTraits {
  static constexpr const char *name = "rdna3";
  static constexpr rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Rdna3;
  static const IsaExecutionBackend &backend() { return rdna3::execution_backend(); }
  static constexpr bool inactive_uses_bound_ctrl = true;
  using MachineInst = rdna3::MachineInst;
  using VopcMachineInst = rdna3::VopcMachineInst;
  using Vop1VopDpp16MachineInst = rdna3::Vop1VopDpp16MachineInst;
  using Vop1DppTestMachineInst = rdna3::Vop1VopDpp16MachineInst;
  using Vop1VopDpp8MachineInst = rdna3::Vop1VopDpp8MachineInst;
  using VopcVopDpp16MachineInst = rdna3::VopcVopDpp16MachineInst;
  using Vop3VopDpp16MachineInst = rdna3::Vop3VopDpp16MachineInst;
  using Vop3pVopDpp16MachineInst = rdna3::Vop3pVopDpp16MachineInst;
  using Vop3SdstEncVopDpp16MachineInst = rdna3::Vop3SdstEncVopDpp16MachineInst;
  using VMovB32Vop1 = rdna3::VMovB32Vop1;
  using VCmpEqU32Vopc = rdna3::VCmpEqU32Vopc;
  using VCmpxEqU32Vopc = rdna3::VCmpxEqU32Vopc;
  using VCmpEqU32Vop3 = rdna3::VCmpEqU32Vop3;
  using VCmpxEqU32Vop3 = rdna3::VCmpxEqU32Vop3;
  using VFmaMixF32Vop3p = rdna3::VFmaMixF32Vop3p;
  using VAddCoCiU32Vop3SdstEnc = rdna3::VAddCoCiU32Vop3SdstEnc;
  using VSubCoU32Vop3SdstEnc = rdna3::VSubCoU32Vop3SdstEnc;
  using VSubrevCoU32Vop3SdstEnc = rdna3::VSubrevCoU32Vop3SdstEnc;
  static void set_aligned_vop3p_opsel(Vop3pVopDpp16MachineInst &raw) {
    raw.op_sel = 0;
    raw.op_sel_hi = 0x3;
    raw.op_sel_hi_2 = 1;
  }
};

struct Rdna3_5DppTraits {
  static constexpr const char *name = "rdna3_5";
  static constexpr rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Rdna3_5;
  static const IsaExecutionBackend &backend() { return rdna3_5::execution_backend(); }
  static constexpr bool inactive_uses_bound_ctrl = true;
  using MachineInst = rdna3_5::MachineInst;
  using VopcMachineInst = rdna3_5::VopcMachineInst;
  using Vop1VopDpp16MachineInst = rdna3_5::Vop1VopDpp16MachineInst;
  using Vop1DppTestMachineInst = rdna3_5::Vop1VopDpp16MachineInst;
  using Vop1VopDpp8MachineInst = rdna3_5::Vop1VopDpp8MachineInst;
  using VopcVopDpp16MachineInst = rdna3_5::VopcVopDpp16MachineInst;
  using Vop3VopDpp16MachineInst = rdna3_5::Vop3VopDpp16MachineInst;
  using Vop3pVopDpp16MachineInst = rdna3_5::Vop3pVopDpp16MachineInst;
  using Vop3SdstEncVopDpp16MachineInst = rdna3_5::Vop3SdstEncVopDpp16MachineInst;
  using VMovB32Vop1 = rdna3_5::VMovB32Vop1;
  using VCmpEqU32Vopc = rdna3_5::VCmpEqU32Vopc;
  using VCmpxEqU32Vopc = rdna3_5::VCmpxEqU32Vopc;
  using VCmpEqU32Vop3 = rdna3_5::VCmpEqU32Vop3;
  using VCmpxEqU32Vop3 = rdna3_5::VCmpxEqU32Vop3;
  using VFmaMixF32Vop3p = rdna3_5::VFmaMixF32Vop3p;
  using VAddCoCiU32Vop3SdstEnc = rdna3_5::VAddCoCiU32Vop3SdstEnc;
  using VSubCoU32Vop3SdstEnc = rdna3_5::VSubCoU32Vop3SdstEnc;
  using VSubrevCoU32Vop3SdstEnc = rdna3_5::VSubrevCoU32Vop3SdstEnc;
  static void set_aligned_vop3p_opsel(Vop3pVopDpp16MachineInst &raw) {
    raw.op_sel = 0;
    raw.op_sel_hi = 0x3;
    raw.op_sel_hi_2 = 1;
  }
};

struct Gfx1250DppTraits {
  static constexpr const char *name = "gfx1250";
  static constexpr rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Cdna5;
  static const IsaExecutionBackend &backend() { return cdna5::execution_backend(); }
  static constexpr uint32_t wf_size = 32;
  static constexpr bool inactive_uses_bound_ctrl = true;
  using MachineInst = cdna5::MachineInst;
  using VopcMachineInst = cdna5::VopcMachineInst;
  using Vop1VopDpp16MachineInst = cdna5::Vop1VopDpp16MachineInst;
  using Vop2DppCarryMachineInst = cdna5::Vop2VopDpp16MachineInst;
  using Vop1DppTestMachineInst = cdna5::Vop1VopDpp16MachineInst;
  using Vop1VopDpp8MachineInst = cdna5::Vop1VopDpp8MachineInst;
  using Vop1Dpp64MachineInst = cdna5::Vop1VopDpp16MachineInst;
  using VopcVopDpp16MachineInst = cdna5::VopcVopDpp16MachineInst;
  using Vop3VopDpp16MachineInst = cdna5::Vop3VopDpp16MachineInst;
  using Vop3pVopDpp16MachineInst = cdna5::Vop3pVopDpp16MachineInst;
  using Vop3SdstEncVopDpp16MachineInst = cdna5::Vop3SdstEncVopDpp16MachineInst;
  using VMovB32Vop1 = cdna5::VMovB32Vop1;
  using VMovB64Vop1 = cdna5::VMovB64Vop1;
  using Vop2DppCarryInst = cdna5::VAddCoCiU32Vop2;
  using VCmpEqU32Vopc = cdna5::VCmpEqU32Vopc;
  using VCmpxEqU32Vopc = cdna5::VCmpxEqU32Vopc;
  using VCmpEqU32Vop3 = cdna5::VCmpEqU32Vop3;
  using VCmpxEqU32Vop3 = cdna5::VCmpxEqU32Vop3;
  using VFmaMixF32Vop3p = cdna5::VFmaMixF32Vop3p;
  using VAddCoCiU32Vop3SdstEnc = cdna5::VAddCoCiU32Vop3SdstEnc;
  using VSubCoU32Vop3SdstEnc = cdna5::VSubCoU32Vop3SdstEnc;
  using VSubrevCoU32Vop3SdstEnc = cdna5::VSubrevCoU32Vop3SdstEnc;
  static constexpr bool dpp_carry_has_fi = true;
  static constexpr bool dpp_carry_has_carry_in = true;
  static void set_aligned_vop3p_opsel(Vop3pVopDpp16MachineInst &raw) {
    raw.opsel = 0;
    raw.opsel_hi = 0x3;
    raw.opsel_hi_2 = 1;
  }
};

template <typename Traits> void generated_dpp_instruction_reuse_reads_current_source() {
  SCOPED_TRACE(Traits::name);
  ScopedIsaExecutionBackend execution_backend_scope{&Traits::backend()};
  amdgpu::GpuMemory mem(std::string(Traits::name) + "_dpp_reuse_mem");
  amdgpu::L2Cache l2(std::string(Traits::name) + "_dpp_reuse_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = Traits::arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;
  auto cu =
      amdgpu::ComputeUnitCore::create(std::string(Traits::name) + "_dpp_reuse_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(wf->wf_size() == 64 ? ~0ULL : 0xFFFFFFFFULL);

  constexpr uint32_t kSrc = 4;
  constexpr uint32_t kDst = 8;
  uint32_t vbase = wf->vgpr_alloc().base;

  typename Traits::Vop1DppTestMachineInst raw{};
  raw.src0 = amdgpu::SRC_DPP;
  raw.vsrc0 = kSrc;
  raw.vdst = kDst;
  raw.dpp_ctrl = 0xB1; // quad_perm:[1,0,3,2]
  raw.bound_ctrl = 1;
  raw.bank_mask = 0xF;
  raw.row_mask = 0xF;

  typename Traits::VMovB32Vop1 inst(reinterpret_cast<const typename Traits::MachineInst *>(&raw));
  const Operand *architectural_src0 = inst.src_operand(0);
  ASSERT_NE(architectural_src0, nullptr);

  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vbase + kSrc, lane, 0x10000000u + lane);
  }
  inst.execute_impl(*wf);
  EXPECT_EQ(inst.src_operand(0), architectural_src0);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 0), 0x10000001u);

  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vbase + kSrc, lane, 0x20000000u + lane);
  }
  inst.execute_impl(*wf);
  EXPECT_EQ(inst.src_operand(0), architectural_src0);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 0), 0x20000001u);
}

template <typename Traits> void wave32_sdwa_explicit_compare_writes_only_destination_low() {
  SCOPED_TRACE(Traits::name);
  ScopedIsaExecutionBackend execution_backend_scope{&Traits::backend()};
  amdgpu::GpuMemory mem(std::string(Traits::name) + "_sdwa_sdst_mem");
  amdgpu::L2Cache l2(std::string(Traits::name) + "_sdwa_sdst_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = Traits::arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;
  auto cu =
      amdgpu::ComputeUnitCore::create(std::string(Traits::name) + "_sdwa_sdst_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 32u);

  constexpr uint32_t kSdst = 4;
  constexpr uint32_t kSource0 = 0;
  constexpr uint32_t kSource1 = 1;
  constexpr uint32_t kAdjacentSentinel = 0xA5A55A5Au;
  constexpr uint64_t kOldVcc = 0xC3C33C3C00000000ULL;
  const uint32_t sb = wf->sgpr_alloc().base;
  const uint32_t vb = wf->vgpr_alloc().base;

  typename Traits::VopcVopSdwaSdstEncMachineInst raw{};
  raw.src0 = amdgpu::SRC_SDWA;
  raw.vsrc1 = kSource1;
  raw.op = Traits::vcmp_eq_u32_op;
  raw.encoding = Traits::vopc_encoding;
  raw.vsrc0 = kSource0;
  raw.sdst = kSdst;
  raw.sd = 1;
  raw.src0_sel = amdgpu::sdwa::DWORD;
  raw.src1_sel = amdgpu::sdwa::DWORD;
  typename Traits::VCmpEqU32Vopc inst(reinterpret_cast<const typename Traits::MachineInst *>(&raw));

  wf->set_exec(0xFFFFFFFFULL);
  wf->set_vcc_raw(kOldVcc);
  cu->write_sgpr(sb + kSdst, 0);
  cu->write_sgpr(sb + kSdst + 1, kAdjacentSentinel);
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vb + kSource0, lane, lane + 1);
    cu->write_vgpr(vb + kSource1, lane, lane + 1);
  }

  inst.execute_impl(*wf);

  EXPECT_EQ(cu->read_sgpr(sb + kSdst), 0xFFFFFFFFu);
  EXPECT_EQ(cu->read_sgpr(sb + kSdst + 1), kAdjacentSentinel);
  EXPECT_EQ(wf->vcc(), kOldVcc);
}

template <typename Traits> void cdna_generated_vop1_uses_shared_row_broadcast() {
  SCOPED_TRACE(Traits::name);
  ScopedIsaExecutionBackend execution_backend_scope{&Traits::backend()};
  amdgpu::GpuMemory mem(std::string(Traits::name) + "_dpp_broadcast_mem");
  amdgpu::L2Cache l2(std::string(Traits::name) + "_dpp_broadcast_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = Traits::arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 104;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create(std::string(Traits::name) + "_dpp_broadcast_cu", cfg,
                                            &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 64u);
  wf->set_exec(~0ULL);

  constexpr uint32_t kSrc = 4;
  constexpr uint32_t kDst = 8;
  const uint32_t vbase = wf->vgpr_alloc().base;

  for (bool alias : {false, true}) {
    const uint32_t dst = alias ? kSrc : kDst;
    SCOPED_TRACE(testing::Message() << "alias=" << alias);
    for (uint32_t dpp_ctrl : {amdgpu::dpp::ROW_BCAST15, amdgpu::dpp::ROW_BCAST31}) {
      SCOPED_TRACE(testing::Message() << "dpp_ctrl=" << dpp_ctrl);
      for (uint32_t bound_ctrl : {0u, 1u}) {
        SCOPED_TRACE(testing::Message() << "bound_ctrl=" << bound_ctrl);
        // Seed the source last so it also wins when the destination aliases it.
        for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
          cu->write_vgpr(vbase + dst, lane, 0xDEAD0000u + lane);
          cu->write_vgpr(vbase + kSrc, lane, 0x1000u + lane);
        }
        typename Traits::Vop1VopDppMachineInst raw{};
        raw.src0 = amdgpu::SRC_DPP;
        raw.vsrc0 = kSrc;
        raw.vdst = dst;
        raw.dpp_ctrl = dpp_ctrl;
        raw.bound_ctrl = bound_ctrl;
        raw.bank_mask = 0xF;
        raw.row_mask = 0xF;
        typename Traits::VMovB32Vop1 inst(
            reinterpret_cast<const typename Traits::MachineInst *>(&raw));
        inst.execute_impl(*wf);
        for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
          const uint32_t source = dpp_ctrl == amdgpu::dpp::ROW_BCAST15
                                      ? (lane < 16 ? lane : (lane & ~15u) - 1)
                                      : (lane < 32 ? lane : 31);
          EXPECT_EQ(cu->read_vgpr(vbase + dst, lane), 0x1000u + source) << lane;
        }
      }
    }
  }
}

template <typename Traits> void cdna_generated_vop1_dpp_write_mask_honors_bound_ctrl() {
  SCOPED_TRACE(Traits::name);
  ScopedIsaExecutionBackend execution_backend_scope{&Traits::backend()};
  amdgpu::GpuMemory mem(std::string(Traits::name) + "_dpp_write_mask_mem");
  amdgpu::L2Cache l2(std::string(Traits::name) + "_dpp_write_mask_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = Traits::arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 104;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create(std::string(Traits::name) + "_dpp_write_mask_cu", cfg,
                                            &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 64u);
  wf->set_exec(~0ULL);

  constexpr uint32_t kSrc = 4;
  constexpr uint32_t kDst = 8;
  uint32_t vbase = wf->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vbase + kSrc, lane, 0x1000u + lane);
    cu->write_vgpr(vbase + kDst, lane, 0xDEAD0000u + lane);
  }

  typename Traits::Vop1VopDppMachineInst raw{};
  raw.src0 = amdgpu::SRC_DPP;
  raw.vsrc0 = kSrc;
  raw.vdst = kDst;
  raw.dpp_ctrl = amdgpu::dpp::ROW_SHR1;
  raw.bound_ctrl = 0;
  raw.bank_mask = 0xF;
  raw.row_mask = 0xF;

  typename Traits::VMovB32Vop1 inst(reinterpret_cast<const typename Traits::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 0), 0xDEAD0000u);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 15), 0x100Eu);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 16), 0xDEAD0010u);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 31), 0x101Eu);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 32), 0xDEAD0020u);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 47), 0x102Eu);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 48), 0xDEAD0030u);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 63), 0x103Eu);
}

template <typename Traits> void wave32_generated_vop1_dpp_write_mask_honors_bound_ctrl() {
  SCOPED_TRACE(Traits::name);
  ScopedIsaExecutionBackend execution_backend_scope{&Traits::backend()};
  amdgpu::GpuMemory mem(std::string(Traits::name) + "_dpp_vop1_wave32_write_mask_mem");
  amdgpu::L2Cache l2(std::string(Traits::name) + "_dpp_vop1_wave32_write_mask_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = Traits::arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create(
      std::string(Traits::name) + "_dpp_vop1_wave32_write_mask_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 32u);
  wf->set_exec(0xFFFFFFFFULL);

  constexpr uint32_t kSrc = 4;
  constexpr uint32_t kDst = 8;
  uint32_t vbase = wf->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vbase + kSrc, lane, 0x1000u + lane);
    cu->write_vgpr(vbase + kDst, lane, 0xDEAD0000u + lane);
  }

  typename Traits::Vop1VopDpp16MachineInst raw{};
  raw.src0 = amdgpu::SRC_DPP;
  raw.vsrc0 = kSrc;
  raw.vdst = kDst;
  raw.dpp_ctrl = amdgpu::dpp::ROW_SHR1;
  raw.bound_ctrl = 0;
  raw.bank_mask = 0xF;
  raw.row_mask = 0xF;

  typename Traits::VMovB32Vop1 inst(reinterpret_cast<const typename Traits::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  for (uint32_t lane = 0; lane < 32; ++lane) {
    uint32_t expected = lane % 16 == 0 ? 0xDEAD0000u + lane : 0x1000u + lane - 1;
    EXPECT_EQ(cu->read_vgpr(vbase + kDst, lane), expected);
  }
}

template <typename Traits> void generated_vop1_dpp64_preserves_masked_destination() {
  SCOPED_TRACE(Traits::name);
  ScopedIsaExecutionBackend execution_backend_scope{&Traits::backend()};
  amdgpu::GpuMemory mem(std::string(Traits::name) + "_dpp_vop1_b64_mask_mem");
  amdgpu::L2Cache l2(std::string(Traits::name) + "_dpp_vop1_b64_mask_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = Traits::arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create(std::string(Traits::name) + "_dpp_vop1_b64_mask_cu",
                                            cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), Traits::wf_size);
  wf->set_exec(Traits::wf_size == 64 ? ~0ULL : 0xFFFFFFFFULL);

  constexpr uint32_t kSrc = 4;
  constexpr uint32_t kDst = 8;
  constexpr uint64_t kSrcBase = 0x1122334400005000ULL;
  constexpr uint64_t kOldDstBase = 0xA5A500005A5A0000ULL;
  uint32_t vbase = wf->vgpr_alloc().base;
  uint64_t source_values[64]{};
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    source_values[lane] = kSrcBase + (static_cast<uint64_t>(lane) << 32) + lane;
    const uint64_t old_dst = kOldDstBase + lane;
    cu->write_vgpr(vbase + kSrc, lane, static_cast<uint32_t>(source_values[lane]));
    cu->write_vgpr(vbase + kSrc + 1, lane, static_cast<uint32_t>(source_values[lane] >> 32));
    cu->write_vgpr(vbase + kDst, lane, static_cast<uint32_t>(old_dst));
    cu->write_vgpr(vbase + kDst + 1, lane, static_cast<uint32_t>(old_dst >> 32));
  }

  typename Traits::Vop1Dpp64MachineInst raw{};
  raw.src0 = amdgpu::SRC_DPP;
  raw.vsrc0 = kSrc;
  raw.vdst = kDst;
  raw.dpp_ctrl = amdgpu::dpp::ROW_SELECT_BASE;
  raw.bound_ctrl = 1;
  raw.bank_mask = 0xF;
  raw.row_mask = 0x1;

  typename Traits::VMovB64Vop1 inst(reinterpret_cast<const typename Traits::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    const uint64_t actual = static_cast<uint64_t>(cu->read_vgpr(vbase + kDst, lane)) |
                            (static_cast<uint64_t>(cu->read_vgpr(vbase + kDst + 1, lane)) << 32);
    const uint64_t expected = lane < 16 ? source_values[0] : kOldDstBase + lane;
    EXPECT_EQ(actual, expected) << "lane " << lane;
  }
}

void rdna4_generated_vop1_64_preserves_inactive_destination() {
  ScopedIsaExecutionBackend execution_backend_scope{&rdna4::execution_backend()};
  amdgpu::GpuMemory mem("rdna4_vop1_f64_exec_mask_mem");
  amdgpu::L2Cache l2("rdna4_vop1_f64_exec_mask_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create("rdna4_vop1_f64_exec_mask_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 32u);
  constexpr uint64_t kExec = 0x55555555ULL;
  wf->set_exec(kExec);

  constexpr uint32_t kSrc = 4;
  constexpr uint32_t kDst = 8;
  constexpr uint64_t kOldDstBase = 0xA5A500005A5A0000ULL;
  uint32_t vbase = wf->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    const uint64_t old_dst = kOldDstBase + lane;
    cu->write_vgpr(vbase + kSrc, lane, 100u + lane);
    cu->write_vgpr(vbase + kDst, lane, static_cast<uint32_t>(old_dst));
    cu->write_vgpr(vbase + kDst + 1, lane, static_cast<uint32_t>(old_dst >> 32));
  }

  rdna4::Vop1MachineInst raw{};
  raw.src0 = 256 + kSrc;
  raw.vdst = kDst;

  rdna4::VCvtF64I32Vop1 inst(reinterpret_cast<const rdna4::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    const uint64_t expected = (kExec & (1ULL << lane))
                                  ? std::bit_cast<uint64_t>(static_cast<double>(100u + lane))
                                  : kOldDstBase + lane;
    EXPECT_EQ(cu->read_vgpr(vbase + kDst, lane), static_cast<uint32_t>(expected))
        << "low dword, lane " << lane;
    EXPECT_EQ(cu->read_vgpr(vbase + kDst + 1, lane), static_cast<uint32_t>(expected >> 32))
        << "high dword, lane " << lane;
  }
}

template <typename Traits> void generated_vop1_dpp64_input_permutes_both_words() {
  SCOPED_TRACE(Traits::name);
  ScopedIsaExecutionBackend execution_backend_scope{&Traits::backend()};
  amdgpu::GpuMemory mem(std::string(Traits::name) + "_dpp_vop1_b64_input_mem");
  amdgpu::L2Cache l2(std::string(Traits::name) + "_dpp_vop1_b64_input_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = Traits::arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create(std::string(Traits::name) + "_dpp_vop1_b64_input_cu",
                                            cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), Traits::wf_size);

  constexpr uint32_t kSrc = 4;
  constexpr uint32_t kDst = 8;
  uint32_t vbase = wf->vgpr_alloc().base;
  uint64_t source_values[64]{};
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    source_values[lane] = 0x2468ACE000001000ULL + (static_cast<uint64_t>(lane) << 32) + lane;
    cu->write_vgpr(vbase + kSrc, lane, static_cast<uint32_t>(source_values[lane]));
    cu->write_vgpr(vbase + kSrc + 1, lane, static_cast<uint32_t>(source_values[lane] >> 32));
  }
  // Every selected source contains meaningful data in both physical VGPRs;
  // losing or independently permuting either word changes the moved value.
  for (uint32_t row = 0; row < wf->wf_size() / 16; ++row) {
    uint64_t value = source_values[row * 16 + 3];
    ASSERT_NE(static_cast<uint32_t>(value), 0u);
    ASSERT_NE(static_cast<uint32_t>(value >> 32), 0u);
  }

  typename Traits::Vop1Dpp64MachineInst raw{};
  raw.src0 = amdgpu::SRC_DPP;
  raw.vsrc0 = kSrc;
  raw.vdst = kDst;
  raw.dpp_ctrl = amdgpu::dpp::ROW_SELECT_BASE + 3;
  raw.bound_ctrl = 1;
  raw.bank_mask = 0xF;
  raw.row_mask = 0xF;

  typename Traits::VMovB64Vop1 inst(reinterpret_cast<const typename Traits::MachineInst *>(&raw));
  wf->set_exec(Traits::wf_size == 64 ? ~0ULL : 0xFFFFFFFFULL);
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vbase + kDst, lane, 0xDEADBEEFu);
    cu->write_vgpr(vbase + kDst + 1, lane, 0xBAD0C0DEu);
  }

  inst.execute_impl(*wf);

  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    uint32_t source_lane = (lane & ~15u) + 3u;
    uint64_t actual = static_cast<uint64_t>(cu->read_vgpr(vbase + kDst, lane)) |
                      (static_cast<uint64_t>(cu->read_vgpr(vbase + kDst + 1, lane)) << 32);
    EXPECT_EQ(actual, source_values[source_lane]) << "lane " << lane;
  }
}

template <typename Traits> void wave32_generated_vop1_dpp16_fetch_inactive_uses_fi() {
  SCOPED_TRACE(Traits::name);
  ScopedIsaExecutionBackend execution_backend_scope{&Traits::backend()};
  amdgpu::GpuMemory mem(std::string(Traits::name) + "_dpp16_fi_mem");
  amdgpu::L2Cache l2(std::string(Traits::name) + "_dpp16_fi_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = Traits::arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;

  auto cu =
      amdgpu::ComputeUnitCore::create(std::string(Traits::name) + "_dpp16_fi_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 32u);

  constexpr uint32_t kSrc = 4;
  constexpr uint32_t kDst = 8;
  constexpr uint32_t kSrcLane0Value = 0xA5A50000u;
  uint32_t vbase = wf->vgpr_alloc().base;

  auto run = [&](uint32_t fi) {
    wf->set_exec(0xFFFFFFFEULL);
    for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
      cu->write_vgpr(vbase + kSrc, lane, kSrcLane0Value + lane);
      cu->write_vgpr(vbase + kDst, lane, 0xDEAD0000u + lane);
    }

    typename Traits::Vop1VopDpp16MachineInst raw{};
    raw.src0 = amdgpu::SRC_DPP;
    raw.vsrc0 = kSrc;
    raw.vdst = kDst;
    raw.dpp_ctrl = amdgpu::dpp::ROW_SHR1;
    raw.fi = fi;
    raw.bound_ctrl = 1;
    raw.bank_mask = 0xF;
    raw.row_mask = 0xF;

    typename Traits::VMovB32Vop1 inst(reinterpret_cast<const typename Traits::MachineInst *>(&raw));
    inst.execute_impl(*wf);
    return cu->read_vgpr(vbase + kDst, 1);
  };

  EXPECT_EQ(run(0), 0u);
  EXPECT_EQ(run(1), kSrcLane0Value);
}

template <typename Traits> void wave32_generated_vop1_dpp16_fi_zero_obeys_arch_bound_ctrl() {
  SCOPED_TRACE(Traits::name);
  ScopedIsaExecutionBackend execution_backend_scope{&Traits::backend()};
  amdgpu::GpuMemory mem(std::string(Traits::name) + "_dpp16_fi_bound_mem");
  amdgpu::L2Cache l2(std::string(Traits::name) + "_dpp16_fi_bound_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = Traits::arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create(std::string(Traits::name) + "_dpp16_fi_bound_cu", cfg,
                                            &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 32u);
  wf->set_exec(0xFFFFFFFEULL);

  constexpr uint32_t kSrc = 4;
  constexpr uint32_t kDst = 8;
  constexpr uint32_t kSrcLane0Value = 0xA5A50000u;
  uint32_t vbase = wf->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vbase + kSrc, lane, kSrcLane0Value + lane);
    cu->write_vgpr(vbase + kDst, lane, 0xDEAD0000u + lane);
  }

  typename Traits::Vop1VopDpp16MachineInst raw{};
  raw.src0 = amdgpu::SRC_DPP;
  raw.vsrc0 = kSrc;
  raw.vdst = kDst;
  raw.dpp_ctrl = amdgpu::dpp::ROW_SHR1;
  raw.fi = 0;
  raw.bound_ctrl = 0;
  raw.bank_mask = 0xF;
  raw.row_mask = 0xF;

  typename Traits::VMovB32Vop1 inst(reinterpret_cast<const typename Traits::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 0), 0xDEAD0000u);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 1), Traits::inactive_uses_bound_ctrl ? 0xDEAD0001u : 0u);
}

void rdna4_wave64_generated_vop1_dpp16_fetch_inactive_uses_upper_exec_bit() {
  ScopedIsaExecutionBackend execution_backend_scope{&rdna4::execution_backend()};
  amdgpu::GpuMemory mem("rdna4_wave64_dpp16_fi_mem");
  amdgpu::L2Cache l2("rdna4_wave64_dpp16_fi_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = rdna4::Isa::MAX_SGPRS_PER_WF;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create("rdna4_wave64_dpp16_fi_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf, 64);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 64u);

  constexpr uint32_t kSrc = 4;
  constexpr uint32_t kDst = 8;
  constexpr uint32_t kSrcLane32Value = 0x5A5A0020u;
  uint32_t vbase = wf->vgpr_alloc().base;

  auto run = [&](uint32_t fi) {
    wf->set_exec(~(1ULL << 32u));
    for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
      cu->write_vgpr(vbase + kSrc, lane, 0x5A5A0000u + lane);
      cu->write_vgpr(vbase + kDst, lane, 0xDEAD0000u + lane);
    }

    rdna4::Vop1VopDpp16MachineInst raw{};
    raw.src0 = amdgpu::SRC_DPP;
    raw.vsrc0 = kSrc;
    raw.vdst = kDst;
    raw.dpp_ctrl = amdgpu::dpp::ROW_SHR1;
    raw.fi = fi;
    raw.bound_ctrl = 0;
    raw.bank_mask = 0xF;
    raw.row_mask = 0xF;

    rdna4::VMovB32Vop1 inst(reinterpret_cast<const rdna4::MachineInst *>(&raw));
    inst.execute_impl(*wf);
    return cu->read_vgpr(vbase + kDst, 33);
  };

  EXPECT_EQ(run(0), 0xDEAD0021u);
  EXPECT_EQ(run(1), kSrcLane32Value);
}

void rdna4_wave64_generated_vop1_dpp8_fetch_inactive_uses_upper_exec_bit() {
  ScopedIsaExecutionBackend execution_backend_scope{&rdna4::execution_backend()};
  amdgpu::GpuMemory mem("rdna4_wave64_dpp8_fi_mem");
  amdgpu::L2Cache l2("rdna4_wave64_dpp8_fi_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = rdna4::Isa::MAX_SGPRS_PER_WF;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create("rdna4_wave64_dpp8_fi_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf, 64);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 64u);

  constexpr uint32_t kSrc = 4;
  constexpr uint32_t kDst = 8;
  uint32_t vbase = wf->vgpr_alloc().base;

  struct Dpp8Case {
    uint32_t dst_lane;
    uint32_t src_lane;
  };
  constexpr std::array<Dpp8Case, 2> cases{{
      {33, 32},
      {35, 37},
  }};

  auto set_lane_sel = [](rdna4::Vop1VopDpp8MachineInst &raw, uint32_t dst_lane, uint32_t src_lane) {
    uint32_t selector = src_lane & 7u;
    switch (dst_lane & 7u) {
    case 0:
      raw.lane_sel_0 = selector;
      break;
    case 1:
      raw.lane_sel_1 = selector;
      break;
    case 2:
      raw.lane_sel_2 = selector;
      break;
    case 3:
      raw.lane_sel_3 = selector;
      break;
    case 4:
      raw.lane_sel_4 = selector;
      break;
    case 5:
      raw.lane_sel_5 = selector;
      break;
    case 6:
      raw.lane_sel_6 = selector;
      break;
    case 7:
      raw.lane_sel_7 = selector;
      break;
    }
  };

  auto run = [&](const Dpp8Case &test_case, uint32_t src0_marker) {
    wf->set_exec(~(1ULL << test_case.src_lane));
    for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
      cu->write_vgpr(vbase + kSrc, lane, 0x6B6B0000u + lane);
      cu->write_vgpr(vbase + kDst, lane, 0xDEAD0000u + lane);
    }

    rdna4::Vop1VopDpp8MachineInst raw{};
    raw.src0 = src0_marker;
    raw.vsrc0 = kSrc;
    raw.vdst = kDst;
    set_lane_sel(raw, test_case.dst_lane, test_case.src_lane);

    rdna4::VMovB32Vop1 inst(reinterpret_cast<const rdna4::MachineInst *>(&raw));
    inst.execute_impl(*wf);
    return cu->read_vgpr(vbase + kDst, test_case.dst_lane);
  };

  for (const auto &test_case : cases) {
    SCOPED_TRACE("dst lane " + std::to_string(test_case.dst_lane) + " src lane " +
                 std::to_string(test_case.src_lane));
    EXPECT_EQ(run(test_case, amdgpu::SRC_DPP8_FI_0), 0u);
    EXPECT_EQ(run(test_case, amdgpu::SRC_DPP8_FI_1), 0x6B6B0000u + test_case.src_lane);
  }
}

void rdna4_wave64_generated_dpp_compares_mask_upper_results() {
  ScopedIsaExecutionBackend execution_backend_scope{&rdna4::execution_backend()};
  amdgpu::GpuMemory mem("rdna4_wave64_dpp_compare_mem");
  amdgpu::L2Cache l2("rdna4_wave64_dpp_compare_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = rdna4::Isa::MAX_SGPRS_PER_WF;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create("rdna4_wave64_dpp_compare_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf, 64);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 64u);

  constexpr uint32_t kSrc0 = 4;
  constexpr uint32_t kSrc1 = 8;
  constexpr uint32_t kScalarDst = 12;
  constexpr uint64_t kOldExec = ~((1ULL << 50) | (1ULL << 57));
  // Lane 49 is the only active, row/bank-enabled lane whose comparison is
  // true. Invalid-source and row/bank-masked compare results are zero rather
  // than restored from the old VCC, SGPR, or EXEC value.
  constexpr uint64_t kExpected = 1ULL << 49;
  uint32_t vbase = wf->vgpr_alloc().base;
  uint32_t sbase = wf->sgpr_alloc().base;
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vbase + kSrc0, lane, 0x1000u + lane);
    cu->write_vgpr(vbase + kSrc1, lane, 0xDEAD0000u + lane);
  }
  // Lane 49 is a valid, enabled true result (it selects source lane 48).
  cu->write_vgpr(vbase + kSrc1, 49, 0x1030u);

  auto make_vopc = [] {
    rdna4::VopcVopDpp16MachineInst raw{};
    raw.src0 = amdgpu::SRC_DPP;
    raw.vsrc0 = kSrc0;
    raw.vsrc1 = kSrc1;
    raw.dpp_ctrl = amdgpu::dpp::ROW_SHR1;
    raw.fi = 0;
    raw.bound_ctrl = 0;
    raw.bank_mask = 0xD;
    raw.row_mask = 0x8;
    return raw;
  };
  auto make_vop3 = [] {
    rdna4::Vop3VopDpp16MachineInst raw{};
    raw.vdst = kScalarDst;
    raw.src0 = amdgpu::SRC_DPP;
    raw.src1 = 256 + kSrc1;
    raw.vsrc0 = kSrc0;
    raw.dpp_ctrl = amdgpu::dpp::ROW_SHR1;
    raw.fi = 0;
    raw.bound_ctrl = 0;
    raw.bank_mask = 0xD;
    raw.row_mask = 0x8;
    return raw;
  };

  wf->set_exec(kOldExec);
  wf->set_vcc(~0ULL);
  auto vopc_raw = make_vopc();
  rdna4::VCmpEqU32Vopc vopc(reinterpret_cast<const rdna4::MachineInst *>(&vopc_raw));
  vopc.execute_impl(*wf);
  EXPECT_EQ(wf->vcc(), kExpected);

  wf->set_exec(kOldExec);
  auto vopcx_raw = make_vopc();
  rdna4::VCmpxEqU32Vopc vopcx(reinterpret_cast<const rdna4::MachineInst *>(&vopcx_raw));
  vopcx.execute_impl(*wf);
  EXPECT_EQ(wf->exec(), kExpected);

  wf->set_exec(kOldExec);
  cu->write_sgpr(sbase + kScalarDst, 0xFFFFFFFFu);
  cu->write_sgpr(sbase + kScalarDst + 1, 0xFFFFFFFFu);
  auto vop3_raw = make_vop3();
  rdna4::VCmpEqU32Vop3 vop3(reinterpret_cast<const rdna4::MachineInst *>(&vop3_raw));
  vop3.execute_impl(*wf);
  EXPECT_EQ(cu->read_sgpr(sbase + kScalarDst), 0u);
  EXPECT_EQ(cu->read_sgpr(sbase + kScalarDst + 1), static_cast<uint32_t>(kExpected >> 32));

  wf->set_exec(kOldExec);
  auto vop3x_raw = make_vop3();
  rdna4::VCmpxEqU32Vop3 vop3x(reinterpret_cast<const rdna4::MachineInst *>(&vop3x_raw));
  vop3x.execute_impl(*wf);
  EXPECT_EQ(wf->exec(), kExpected);
}

void rdna4_generated_vop2_dpp_inactive_source_preserves_destination() {
  ScopedIsaExecutionBackend execution_backend_scope{&rdna4::execution_backend()};
  amdgpu::GpuMemory mem("rdna4_vop2_dpp_inactive_mem");
  amdgpu::L2Cache l2("rdna4_vop2_dpp_inactive_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = rdna4::Isa::MAX_SGPRS_PER_WF;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("rdna4_vop2_dpp_inactive_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0xFFFFFFFEULL);

  constexpr uint32_t kSrc0 = 4;
  constexpr uint32_t kSrc1 = 8;
  constexpr uint32_t kDst = 12;
  uint32_t vbase = wf->vgpr_alloc().base;
  cu->write_vgpr(vbase + kSrc0, 0, std::bit_cast<uint32_t>(1.0f));
  cu->write_vgpr(vbase + kSrc1, 1, std::bit_cast<uint32_t>(2.0f));
  cu->write_vgpr(vbase + kDst, 1, std::bit_cast<uint32_t>(42.0f));

  rdna4::Vop2VopDpp16MachineInst raw{};
  raw.src0 = amdgpu::SRC_DPP;
  raw.vsrc0 = kSrc0;
  raw.vsrc1 = kSrc1;
  raw.vdst = kDst;
  raw.dpp_ctrl = amdgpu::dpp::ROW_SHR1;
  raw.fi = 0;
  raw.bound_ctrl = 0;
  raw.bank_mask = 0xF;
  raw.row_mask = 0xF;
  rdna4::VAddF32Vop2 inst(reinterpret_cast<const rdna4::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 1), std::bit_cast<uint32_t>(42.0f));
}

template <typename Traits> void generated_vop2_dpp_carry_masks() {
  SCOPED_TRACE(Traits::name);
  ScopedIsaExecutionBackend execution_backend_scope{&Traits::backend()};
  amdgpu::GpuMemory mem(std::string(Traits::name) + "_vop2_dpp_carry_mem");
  amdgpu::L2Cache l2(std::string(Traits::name) + "_vop2_dpp_carry_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = Traits::arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create(std::string(Traits::name) + "_vop2_dpp_carry_cu", cfg,
                                            &mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), Traits::wf_size);

  constexpr uint32_t kSrc0 = 4;
  constexpr uint32_t kSrc1 = 8;
  constexpr uint32_t kDst = 12;
  constexpr uint32_t kSentinel = 0xCAFE1234u;
  uint32_t vbase = wf->vgpr_alloc().base;

  auto make_raw = [] {
    typename Traits::Vop2DppCarryMachineInst raw{};
    raw.src0 = amdgpu::SRC_DPP;
    raw.vsrc0 = kSrc0;
    raw.vsrc1 = kSrc1;
    raw.vdst = kDst;
    raw.dpp_ctrl = amdgpu::dpp::ROW_SHR1;
    if constexpr (Traits::dpp_carry_has_fi) {
      raw.fi = 1;
    }
    raw.bound_ctrl = 0;
    raw.bank_mask = 0xF;
    raw.row_mask = 0xF;
    return raw;
  };

  auto execute = [&](const typename Traits::Vop2DppCarryMachineInst &raw) {
    typename Traits::Vop2DppCarryInst inst(
        reinterpret_cast<const typename Traits::MachineInst *>(&raw));
    inst.execute_impl(*wf);
  };

  auto fill_vgprs = [&](uint32_t src0, uint32_t src1) {
    for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
      cu->write_vgpr(vbase + kSrc0, lane, src0);
      cu->write_vgpr(vbase + kSrc1, lane, src1);
      cu->write_vgpr(vbase + kDst, lane, kSentinel);
    }
  };

  const uint64_t full_exec = wf->wf_size() == 64 ? ~0ULL : 0xFFFFFFFFULL;
  const uint64_t vcc_hi_sentinel = wf->wf_size() == 32 ? 0xA5A5A5A500000000ULL : 0;

  fill_vgprs(0, 0);

  // ROW_SHR1 has no source for lane 0. BOUND_CTRL=0 preserves its VGPR and
  // clears the corresponding carry bit.
  wf->set_exec(full_exec);
  wf->set_vcc_raw(vcc_hi_sentinel | 1);
  auto bc0_raw = make_raw();
  execute(bc0_raw);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 0), kSentinel);
  EXPECT_EQ(wf->vcc(), vcc_hi_sentinel);

  // BOUND_CTRL=1 supplies zero instead, so the lane executes normally and
  // consumes its incoming carry bit.
  wf->set_exec(full_exec);
  wf->set_vcc_raw(vcc_hi_sentinel | 1);
  cu->write_vgpr(vbase + kDst, 0, kSentinel);
  auto bc1_raw = make_raw();
  bc1_raw.bound_ctrl = 1;
  execute(bc1_raw);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 0), Traits::dpp_carry_has_carry_in ? 1u : 0u);
  EXPECT_EQ(wf->vcc(), vcc_hi_sentinel);

  // Disable the first bank within every row.
  fill_vgprs(0xFFFFFFFFu, 1);
  wf->set_exec(full_exec);
  wf->set_vcc_raw(0);
  auto row_bank_raw = make_raw();
  row_bank_raw.dpp_ctrl = amdgpu::dpp::ROW_SELECT_BASE;
  row_bank_raw.bank_mask = 0xE;
  execute(row_bank_raw);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 0), kSentinel);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 4), 0u);
  EXPECT_EQ(wf->vcc(), full_exec & 0xFFF0FFF0FFF0FFF0ULL);

  // Disable a whole row independently of the bank mask.
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vbase + kDst, lane, kSentinel);
  }
  wf->set_exec(full_exec);
  wf->set_vcc_raw(0);
  auto row_mask_raw = make_raw();
  row_mask_raw.dpp_ctrl = amdgpu::dpp::ROW_SELECT_BASE;
  row_mask_raw.row_mask = 0xD;
  execute(row_mask_raw);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 16), kSentinel);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, wf->wf_size() == 64 ? 32 : 0), 0u);
  EXPECT_EQ(wf->vcc(), full_exec & ~0xFFFF0000ULL);

  // On modern DPP16, FI=0 makes lane 1's ROW_SHR1 source invalid when lane
  // 0 is inactive. Both lanes' carry bits clear.
  if constexpr (Traits::dpp_carry_has_fi) {
    fill_vgprs(0, 0);
    wf->set_exec(full_exec & ~1ULL);
    wf->set_vcc_raw(3);
    auto inactive_source_raw = make_raw();
    inactive_source_raw.fi = 0;
    execute(inactive_source_raw);
    EXPECT_EQ(cu->read_vgpr(vbase + kDst, 1), kSentinel);
    EXPECT_EQ(wf->vcc(), 0u);
  } else {
    // CDNA4 is Wave64-only. Verify OOB and inactive-source BOUND_CTRL rules
    // plus active-source reads in upper rows.
    constexpr uint32_t kUpperRowFirstLane = 48;
    fill_vgprs(0, 0);
    wf->set_exec(1ULL << kUpperRowFirstLane);
    wf->set_vcc(1ULL << kUpperRowFirstLane);
    auto upper_invalid_raw = make_raw();
    execute(upper_invalid_raw);
    EXPECT_EQ(cu->read_vgpr(vbase + kDst, kUpperRowFirstLane), kSentinel);
    EXPECT_EQ(wf->vcc(), 0u);

    fill_vgprs(0, 0);
    cu->write_vgpr(vbase + kSrc0, kUpperRowFirstLane, 0xFFFFFFFFu);
    cu->write_vgpr(vbase + kSrc1, kUpperRowFirstLane + 1, 1);
    wf->set_exec(1ULL << (kUpperRowFirstLane + 1));
    wf->set_vcc(1ULL << (kUpperRowFirstLane + 1));
    auto upper_inactive_bc0_raw = make_raw();
    execute(upper_inactive_bc0_raw);
    EXPECT_EQ(cu->read_vgpr(vbase + kDst, kUpperRowFirstLane + 1), kSentinel);
    EXPECT_EQ(wf->vcc(), 0u);

    auto upper_inactive_bc1_raw = make_raw();
    upper_inactive_bc1_raw.bound_ctrl = 1;
    execute(upper_inactive_bc1_raw);
    EXPECT_EQ(cu->read_vgpr(vbase + kDst, kUpperRowFirstLane + 1), 1u);
    EXPECT_EQ(wf->vcc(), 0u);

    fill_vgprs(0, 0);
    cu->write_vgpr(vbase + kSrc0, kUpperRowFirstLane, 0xFFFFFFFFu);
    cu->write_vgpr(vbase + kSrc1, kUpperRowFirstLane + 1, 1);
    wf->set_exec((1ULL << kUpperRowFirstLane) | (1ULL << (kUpperRowFirstLane + 1)));
    wf->set_vcc(0);
    auto upper_valid_raw = make_raw();
    execute(upper_valid_raw);
    EXPECT_EQ(cu->read_vgpr(vbase + kDst, kUpperRowFirstLane), kSentinel);
    EXPECT_EQ(cu->read_vgpr(vbase + kDst, kUpperRowFirstLane + 1), 0u);
    EXPECT_EQ(wf->vcc(), 1ULL << (kUpperRowFirstLane + 1));
  }
}

template <typename Traits> void wave32_generated_vop1_dpp8_fetch_inactive_uses_fi() {
  SCOPED_TRACE(Traits::name);
  ScopedIsaExecutionBackend execution_backend_scope{&Traits::backend()};
  amdgpu::GpuMemory mem(std::string(Traits::name) + "_dpp8_fi_mem");
  amdgpu::L2Cache l2(std::string(Traits::name) + "_dpp8_fi_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = Traits::arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;

  auto cu =
      amdgpu::ComputeUnitCore::create(std::string(Traits::name) + "_dpp8_fi_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 32u);

  constexpr uint32_t kSrc = 4;
  constexpr uint32_t kDst = 8;
  constexpr uint32_t kSrcLane0Value = 0x5A5A0000u;
  uint32_t vbase = wf->vgpr_alloc().base;

  auto run = [&](uint32_t src0_marker) {
    wf->set_exec(0xFFFFFFFEULL);
    for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
      cu->write_vgpr(vbase + kSrc, lane, kSrcLane0Value + lane);
      cu->write_vgpr(vbase + kDst, lane, 0xDEAD0000u + lane);
    }

    typename Traits::Vop1VopDpp8MachineInst raw{};
    raw.src0 = src0_marker;
    raw.vsrc0 = kSrc;
    raw.vdst = kDst;

    typename Traits::VMovB32Vop1 inst(reinterpret_cast<const typename Traits::MachineInst *>(&raw));
    inst.execute_impl(*wf);
    return cu->read_vgpr(vbase + kDst, 1);
  };

  EXPECT_EQ(run(amdgpu::SRC_DPP8_FI_0), 0u);
  EXPECT_EQ(run(amdgpu::SRC_DPP8_FI_1), kSrcLane0Value);
}

template <typename Traits> void wave32_generated_vopc_dpp_invalid_source_bc0_zeros_result() {
  SCOPED_TRACE(Traits::name);
  ScopedIsaExecutionBackend execution_backend_scope{&Traits::backend()};
  amdgpu::GpuMemory mem(std::string(Traits::name) + "_dpp_vopc_wave32_write_mask_mem");
  amdgpu::L2Cache l2(std::string(Traits::name) + "_dpp_vopc_wave32_write_mask_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = Traits::arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create(
      std::string(Traits::name) + "_dpp_vopc_wave32_write_mask_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 32u);
  wf->set_exec(0xFFFFFFFFULL);

  constexpr uint32_t kSrc0 = 4;
  constexpr uint32_t kSrc1 = 8;
  uint32_t vbase = wf->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    uint32_t src = 0x1000u + lane;
    uint32_t cmp = lane == 0 ? 0u : 0x1000u + lane - 1;
    if (lane == 20) {
      cmp = 0xDEAD0020u;
    }
    cu->write_vgpr(vbase + kSrc0, lane, src);
    cu->write_vgpr(vbase + kSrc1, lane, cmp);
  }

  typename Traits::VopcVopDpp16MachineInst raw{};
  raw.src0 = amdgpu::SRC_DPP;
  raw.vsrc1 = kSrc1;
  raw.vsrc0 = kSrc0;
  raw.dpp_ctrl = amdgpu::dpp::ROW_SHR1;
  raw.fi = 1;
  raw.bound_ctrl = 0;
  raw.bank_mask = 0xF;
  raw.row_mask = 0xF;

  for (uint64_t old_vcc : {0xA5A5A5A500000000ULL, 0x5A5A5A5AFFFFFFFFULL}) {
    wf->set_exec(0xFFFFFFFFULL);
    wf->set_vcc_raw(old_vcc);
    typename Traits::VCmpEqU32Vopc inst(
        reinterpret_cast<const typename Traits::MachineInst *>(&raw));
    inst.execute_impl(*wf);
    EXPECT_EQ(wf->vcc(), (old_vcc & 0xFFFFFFFF00000000ULL) | 0xFFEEFFFEULL);
  }
}

template <typename Traits> void wave32_generated_vopc_dpp_zeros_masked_compare_bits() {
  SCOPED_TRACE(Traits::name);
  ScopedIsaExecutionBackend execution_backend_scope{&Traits::backend()};
  amdgpu::GpuMemory mem(std::string(Traits::name) + "_dpp_vopc_masked_result_mem");
  amdgpu::L2Cache l2(std::string(Traits::name) + "_dpp_vopc_masked_result_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = Traits::arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create(
      std::string(Traits::name) + "_dpp_vopc_masked_result_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 32u);

  constexpr uint64_t kOldExec = 0xFFFFFDFBULL; // source lane 2 and destination lane 9 inactive
  wf->set_exec(kOldExec);

  constexpr uint32_t kSrc0 = 4;
  constexpr uint32_t kSrc1 = 8;
  uint32_t vbase = wf->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vbase + kSrc0, lane, 0x1000u + lane);
    cu->write_vgpr(vbase + kSrc1, lane, 0xDEAD0000u + lane);
  }
  cu->write_vgpr(vbase + kSrc1, 1, 0x1000u);
  cu->write_vgpr(vbase + kSrc1, 0, 0u);
  cu->write_vgpr(vbase + kSrc1, 3, 0u);
  cu->write_vgpr(vbase + kSrc1, 10, 0u);

  typename Traits::VopcVopDpp16MachineInst raw{};
  raw.src0 = amdgpu::SRC_DPP;
  raw.vsrc1 = kSrc1;
  raw.vsrc0 = kSrc0;
  raw.dpp_ctrl = amdgpu::dpp::ROW_SHR1;
  raw.fi = 0;
  raw.bound_ctrl = 0;
  raw.bank_mask = 0xD;
  raw.row_mask = 0x1;

  for (uint64_t old_vcc : {0xA5A5A5A500000000ULL, 0x5A5A5A5AFFFFFFFFULL}) {
    wf->set_exec(kOldExec);
    wf->set_vcc_raw(old_vcc);
    typename Traits::VCmpEqU32Vopc inst(
        reinterpret_cast<const typename Traits::MachineInst *>(&raw));
    inst.execute_impl(*wf);

    // Lane 1 compares true. Lane 0 has an OOB source, while lanes 3 and 10
    // select inactive sources with FI=0; all three invalid-source result bits
    // are forced to zero independently of their old VCC values. Row/bank-
    // masked lanes and inactive destination lanes are also zero.
    EXPECT_EQ(wf->vcc(), (old_vcc & 0xFFFFFFFF00000000ULL) | 0x2u);
  }

  raw.bound_ctrl = 1;
  for (uint64_t old_vcc : {0xA5A5A5A500000000ULL, 0x5A5A5A5AFFFFFFFFULL}) {
    wf->set_exec(kOldExec);
    wf->set_vcc_raw(old_vcc);
    typename Traits::VCmpEqU32Vopc zero_fill(
        reinterpret_cast<const typename Traits::MachineInst *>(&raw));
    zero_fill.execute_impl(*wf);

    // BOUND_CTRL=1 substitutes zero, so the deliberately-zero comparison
    // operands make the same invalid-source lanes true rather than forcing
    // their result bits to zero.
    EXPECT_EQ(wf->vcc(), (old_vcc & 0xFFFFFFFF00000000ULL) | 0x40Bu);
  }
  raw.bound_ctrl = 0;
}

template <typename Traits> void wave32_generated_vop3_dpp_masks_actual_compare_destination() {
  SCOPED_TRACE(Traits::name);
  ScopedIsaExecutionBackend execution_backend_scope{&Traits::backend()};
  amdgpu::GpuMemory mem(std::string(Traits::name) + "_dpp_vop3_cmp_result_mem");
  amdgpu::L2Cache l2(std::string(Traits::name) + "_dpp_vop3_cmp_result_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = Traits::arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create(std::string(Traits::name) + "_dpp_vop3_cmp_result_cu",
                                            cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 32u);

  constexpr uint64_t kOldExec = 0xFFFFFDFBULL;
  constexpr uint32_t kSrc0 = 4;
  constexpr uint32_t kSrc1 = 8;
  constexpr uint32_t kScalarDst = 12;
  uint32_t vbase = wf->vgpr_alloc().base;
  uint32_t sbase = wf->sgpr_alloc().base;
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vbase + kSrc0, lane, 0x1000u + lane);
    cu->write_vgpr(vbase + kSrc1, lane, 0xDEAD0000u + lane);
  }
  cu->write_vgpr(vbase + kSrc1, 1, 0x1000u);

  auto make_raw = [] {
    typename Traits::Vop3VopDpp16MachineInst raw{};
    raw.vdst = kScalarDst;
    raw.src0 = amdgpu::SRC_DPP;
    raw.src1 = 256 + kSrc1;
    raw.vsrc0 = kSrc0;
    raw.dpp_ctrl = amdgpu::dpp::ROW_SHR1;
    raw.fi = 0;
    raw.bound_ctrl = 0;
    raw.bank_mask = 0xD;
    raw.row_mask = 0x1;
    return raw;
  };

  for (uint32_t old_result : {0u, 0xFFFFFFFFu}) {
    wf->set_exec(kOldExec);
    cu->write_sgpr(sbase + kScalarDst, old_result);
    auto cmp_raw = make_raw();
    typename Traits::VCmpEqU32Vop3 cmp(
        reinterpret_cast<const typename Traits::MachineInst *>(&cmp_raw));
    cmp.execute_impl(*wf);
    EXPECT_EQ(cu->read_sgpr(sbase + kScalarDst), 0x2u);
    EXPECT_EQ(wf->exec(), kOldExec);
  }

  wf->set_exec(kOldExec);
  cu->write_sgpr(sbase + kScalarDst, 0xFFFFFFFFu);
  auto cmp_raw = make_raw();
  cmp_raw.bound_ctrl = 1;
  typename Traits::VCmpEqU32Vop3 zero_fill_cmp(
      reinterpret_cast<const typename Traits::MachineInst *>(&cmp_raw));
  zero_fill_cmp.execute_impl(*wf);
  EXPECT_EQ(cu->read_sgpr(sbase + kScalarDst), 0x2u);
  EXPECT_EQ(wf->exec(), kOldExec);

  wf->set_exec(kOldExec);
  auto cmpx_raw = make_raw();
  typename Traits::VCmpxEqU32Vop3 cmpx(
      reinterpret_cast<const typename Traits::MachineInst *>(&cmpx_raw));
  cmpx.execute_impl(*wf);
  EXPECT_EQ(wf->exec(), 0x2u);
}

template <typename Traits> void wave32_generated_legal_vop3p_dpp_masks_vgpr_destination() {
  SCOPED_TRACE(Traits::name);
  ScopedIsaExecutionBackend execution_backend_scope{&Traits::backend()};
  amdgpu::GpuMemory mem(std::string(Traits::name) + "_dpp_vop3p_result_mem");
  amdgpu::L2Cache l2(std::string(Traits::name) + "_dpp_vop3p_result_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = Traits::arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create(std::string(Traits::name) + "_dpp_vop3p_result_cu", cfg,
                                            &mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 32u);

  constexpr uint32_t kSrc0 = 4;
  constexpr uint32_t kSrc1 = 8;
  constexpr uint32_t kSrc2 = 9;
  constexpr uint32_t kDst = 12;
  constexpr uint32_t kPackedF16Two = 0x40004000u;
  constexpr uint32_t kPackedF16Three = 0x42004200u;
  constexpr uint32_t kPackedF16Four = 0x44004400u;
  uint32_t vbase = wf->vgpr_alloc().base;

  auto make_raw = [] {
    typename Traits::Vop3pVopDpp16MachineInst raw{};
    raw.vdst = kDst;
    raw.src0 = amdgpu::SRC_DPP;
    raw.src1 = 256 + kSrc1;
    raw.src2 = 256 + kSrc2;
    raw.vsrc0 = kSrc0;
    Traits::set_aligned_vop3p_opsel(raw);
    raw.dpp_ctrl = amdgpu::dpp::ROW_SHR1;
    raw.fi = 1;
    raw.bound_ctrl = 0;
    raw.bank_mask = 0xF;
    raw.row_mask = 0xF;
    return raw;
  };

  wf->set_exec(0xFFFFFFFFULL);
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vbase + kSrc0, lane, kPackedF16Two);
    cu->write_vgpr(vbase + kSrc1, lane, kPackedF16Three);
    cu->write_vgpr(vbase + kSrc2, lane, kPackedF16Four);
    cu->write_vgpr(vbase + kDst, lane, std::bit_cast<uint32_t>(99.0f + lane));
  }

  auto preserve_raw = make_raw();
  typename Traits::VFmaMixF32Vop3p preserve(
      reinterpret_cast<const typename Traits::MachineInst *>(&preserve_raw));
  preserve.execute_impl(*wf);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 0), std::bit_cast<uint32_t>(99.0f));
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 1), std::bit_cast<uint32_t>(10.0f));

  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vbase + kDst, lane, std::bit_cast<uint32_t>(99.0f + lane));
  }
  auto zero_raw = make_raw();
  zero_raw.bound_ctrl = 1;
  typename Traits::VFmaMixF32Vop3p zero_fill(
      reinterpret_cast<const typename Traits::MachineInst *>(&zero_raw));
  zero_fill.execute_impl(*wf);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 0), std::bit_cast<uint32_t>(4.0f));
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 1), std::bit_cast<uint32_t>(10.0f));

  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vbase + kDst, lane, std::bit_cast<uint32_t>(99.0f + lane));
  }
  auto masked_raw = make_raw();
  masked_raw.dpp_ctrl = amdgpu::dpp::ROW_SELECT_BASE;
  masked_raw.bank_mask = 0xE;
  typename Traits::VFmaMixF32Vop3p masked(
      reinterpret_cast<const typename Traits::MachineInst *>(&masked_raw));
  masked.execute_impl(*wf);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 0), std::bit_cast<uint32_t>(99.0f));
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 3), std::bit_cast<uint32_t>(102.0f));
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 4), std::bit_cast<uint32_t>(10.0f));
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 16), std::bit_cast<uint32_t>(115.0f));
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 20), std::bit_cast<uint32_t>(10.0f));
}

template <typename Traits>
void wave32_generated_vop3_sdst_dpp_masks_vector_and_scalar_destinations() {
  SCOPED_TRACE(Traits::name);
  ScopedIsaExecutionBackend execution_backend_scope{&Traits::backend()};
  amdgpu::GpuMemory mem(std::string(Traits::name) + "_dpp_vop3_sdst_result_mem");
  amdgpu::L2Cache l2(std::string(Traits::name) + "_dpp_vop3_sdst_result_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = Traits::arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create(std::string(Traits::name) + "_dpp_vop3_sdst_result_cu",
                                            cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 32u);

  constexpr uint32_t kSrc0 = 4;
  constexpr uint32_t kSrc1 = 8;
  constexpr uint32_t kDst = 12;
  constexpr uint32_t kCarryIn = 16;
  constexpr uint32_t kCarryOut = 20;
  uint32_t vbase = wf->vgpr_alloc().base;
  uint32_t sbase = wf->sgpr_alloc().base;

  auto make_raw = [] {
    typename Traits::Vop3SdstEncVopDpp16MachineInst raw{};
    raw.vdst = kDst;
    raw.sdst = kCarryOut;
    raw.src0 = amdgpu::SRC_DPP;
    raw.src1 = 256 + kSrc1;
    raw.src2 = kCarryIn;
    raw.vsrc0 = kSrc0;
    raw.dpp_ctrl = amdgpu::dpp::ROW_SHR1;
    raw.fi = 1;
    raw.bound_ctrl = 0;
    raw.bank_mask = 0xF;
    raw.row_mask = 0xF;
    return raw;
  };

  auto initialize = [&] {
    wf->set_exec(0xFFFFFFFFULL);
    cu->write_sgpr(sbase + kCarryIn, 0u);
    cu->write_sgpr(sbase + kCarryIn + 1, 0u);
    cu->write_sgpr(sbase + kCarryOut, 1u);
    cu->write_sgpr(sbase + kCarryOut + 1, 0xA5A5A5A5u);
    for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
      cu->write_vgpr(vbase + kSrc0, lane, lane == 0 ? 0u : 0xFFFFFFFFu);
      cu->write_vgpr(vbase + kSrc1, lane, 1u);
      cu->write_vgpr(vbase + kDst, lane, 0xABCD0000u + lane);
    }
  };

  initialize();
  auto preserve_raw = make_raw();
  typename Traits::VAddCoCiU32Vop3SdstEnc preserve(
      reinterpret_cast<const typename Traits::MachineInst *>(&preserve_raw));
  preserve.execute_impl(*wf);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 0), 0xABCD0000u);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 1), 1u);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 2), 0u);
  EXPECT_EQ(cu->read_sgpr(sbase + kCarryOut), 0xFFFEFFFCu);
  EXPECT_EQ(cu->read_sgpr(sbase + kCarryOut + 1), 0xA5A5A5A5u);

  initialize();
  auto zero_raw = make_raw();
  zero_raw.bound_ctrl = 1;
  typename Traits::VAddCoCiU32Vop3SdstEnc zero_fill(
      reinterpret_cast<const typename Traits::MachineInst *>(&zero_raw));
  zero_fill.execute_impl(*wf);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 0), 1u);
  EXPECT_EQ(cu->read_sgpr(sbase + kCarryOut), 0xFFFEFFFCu);

  initialize();
  // Broadcast lane 0 within each row, then disable the first bank.
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vbase + kSrc0, lane, lane % 16 == 0 ? 0xFFFFFFFFu : 0u);
  }
  cu->write_sgpr(sbase + kCarryOut, 0u);
  auto masked_raw = make_raw();
  masked_raw.dpp_ctrl = amdgpu::dpp::ROW_SELECT_BASE;
  masked_raw.bank_mask = 0xE;
  typename Traits::VAddCoCiU32Vop3SdstEnc masked(
      reinterpret_cast<const typename Traits::MachineInst *>(&masked_raw));
  masked.execute_impl(*wf);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 0), 0xABCD0000u);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 4), 0u);
  EXPECT_EQ(cu->read_sgpr(sbase + kCarryOut), 0xFFF0FFF0u);

  // SUB and SUBREV route the minuend through DPP, including zero-fill at
  // the row boundary. Only the first row is enabled for vector and borrow results.
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vbase + kSrc0, lane, 10 + 3 * lane);
    cu->write_vgpr(vbase + kSrc1, lane, 200 + 11 * lane);
  }
  auto sub_raw = make_raw();
  sub_raw.dpp_ctrl = amdgpu::dpp::ROW_SHL1;
  sub_raw.row_mask = 1;
  sub_raw.bound_ctrl = 1;
  typename Traits::VSubCoU32Vop3SdstEnc sub(
      reinterpret_cast<const typename Traits::MachineInst *>(&sub_raw));
  sub.execute_impl(*wf);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 1), 16u - 211u);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 15), 0u - 365u);
  EXPECT_EQ(cu->read_sgpr(sbase + kCarryOut), 0xFFFFu);
  typename Traits::VSubrevCoU32Vop3SdstEnc subrev(
      reinterpret_cast<const typename Traits::MachineInst *>(&sub_raw));
  subrev.execute_impl(*wf);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 1), 222u - 13u);
  EXPECT_EQ(cu->read_vgpr(vbase + kDst, 15), 0u - 55u);
  EXPECT_EQ(cu->read_sgpr(sbase + kCarryOut), 0x8000u);

  // Use the LLVM encodings to cover both plain-integer DPP forms and the
  // GFX12 scalar-only and inline sources through the public decoder.
  auto decoder = Decoder::create(Traits::arch);
  auto check = [&](std::initializer_list<uint32_t> words, uint32_t expected) {
    auto inst = decoder->decode_window(std::span(words.begin(), words.size()));
    ASSERT_TRUE(inst.succeeded());
    ASSERT_TRUE(cu->execute_instruction(inst.value().get(), *wf).succeeded());
    EXPECT_EQ(cu->read_vgpr(vbase + kDst, 1), expected) << inst.value()->mnemonic();
  };
  check({0x4e1810fa, 0xff090104}, 209);             // v_subrev_nc_u32_dpp
  check({0xd527000c, 0x000210fa, 0xff090104}, 209); // v_subrev_nc_u32_e64_dpp
  if constexpr (Traits::arch == rocjitsu::IsaFamily::Rdna3_5 ||
                Traits::arch == rocjitsu::IsaFamily::Rdna4 ||
                Traits::arch == rocjitsu::IsaFamily::Cdna5) {
    wf->debug_write_sgpr(8, 200);
    check({0xd702140c, 0x02001104}, 187);                  // plain v_subrev_co_u32 reads s8
    check({0xd702140c, 0x000010fa, 0xff090104}, 0u - 13u); // DPP16 with s8
    EXPECT_EQ(wf->debug_read_sgpr(20), 0xffffffffu);
    check({0xd527000c, 0x000102ea, 0x1f58d104}, 0u - 13u); // DPP8 with inline 1
  }
  for (unsigned lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vbase + kSrc0, lane, std::bit_cast<uint32_t>(float(10 + 3 * lane)));
    cu->write_vgpr(vbase + kSrc1, lane, std::bit_cast<uint32_t>(float(200 + 11 * lane)));
  }
  // Floating reverse subtract routes src0 and computes 211 - 16 at lane 1.
  check({0x0a1810fa, 0xff090104}, std::bit_cast<uint32_t>(195.0f));

  // Only lane 1 executes. FI fetches the minuend from inactive lane 2.
  // Using lane 1's own minuend instead would borrow and produce -2.
  wf->set_exec(1u << 1);
  wf->debug_write_sgpr(kCarryIn, 1u << 1);
  cu->write_vgpr(vbase + kSrc0, 1, 13);
  cu->write_vgpr(vbase + kSrc1, 1, 12);
  cu->write_vgpr(vbase + kSrc1, 2, 222);
  // v_subrev_co_ci_u32_e64_dpp v12, s20, v4, v8, s16 dpp8:[1,2,3,4,5,6,7,0] fi:1
  check({0xd522140c, 0x004210ea, 0x1f58d104}, 208);
  EXPECT_EQ(wf->debug_read_sgpr(kCarryOut), 0u);
}

template <typename Traits> void wave32_generated_bc1_compare_families_clear_stale_bits() {
  SCOPED_TRACE(Traits::name);
  ScopedIsaExecutionBackend execution_backend_scope{&Traits::backend()};
  amdgpu::GpuMemory mem(std::string(Traits::name) + "_dpp_bc1_compare_mem");
  amdgpu::L2Cache l2(std::string(Traits::name) + "_dpp_bc1_compare_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = Traits::arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create(std::string(Traits::name) + "_dpp_bc1_compare_cu", cfg,
                                            &mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 32u);

  constexpr uint32_t kSrc0 = 4;
  constexpr uint32_t kSrc1 = 8;
  constexpr uint32_t kScalarDst = 12;
  constexpr uint64_t kActiveExec = 0xFFFFFFDFULL;
  constexpr uint64_t kExpected = 0xFFFEFFDFULL;
  uint32_t vbase = wf->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vbase + kSrc0, lane, 0x1000u + lane);
    cu->write_vgpr(vbase + kSrc1, lane, lane == 0 ? 0u : 0x1000u + lane - 1);
  }

  typename Traits::VopcVopDpp16MachineInst vopc_raw{};
  vopc_raw.src0 = amdgpu::SRC_DPP;
  vopc_raw.vsrc1 = kSrc1;
  vopc_raw.vsrc0 = kSrc0;
  vopc_raw.dpp_ctrl = amdgpu::dpp::ROW_SHR1;
  vopc_raw.fi = 1;
  vopc_raw.bound_ctrl = 1;
  vopc_raw.bank_mask = 0xF;
  vopc_raw.row_mask = 0xF;

  wf->set_exec(kActiveExec);
  constexpr uint64_t kVccHiSentinel = 0xA5A5A5A500000000ULL;
  wf->set_vcc_raw(kVccHiSentinel | 0xFFFFFFFFULL);
  typename Traits::VCmpEqU32Vopc vopc(
      reinterpret_cast<const typename Traits::MachineInst *>(&vopc_raw));
  vopc.execute_impl(*wf);
  EXPECT_EQ(wf->vcc(), kVccHiSentinel | kExpected);

  constexpr uint64_t kOldVcc = 0xA5A5A5A5ULL;
  wf->set_exec(kActiveExec);
  wf->set_vcc_raw(kOldVcc);
  typename Traits::VCmpxEqU32Vopc vopcx(
      reinterpret_cast<const typename Traits::MachineInst *>(&vopc_raw));
  vopcx.execute_impl(*wf);
  EXPECT_EQ(wf->exec(), kExpected);
  EXPECT_EQ(wf->vcc(), kOldVcc);

  typename Traits::Vop3VopDpp16MachineInst vop3_raw{};
  vop3_raw.vdst = kScalarDst;
  vop3_raw.src0 = amdgpu::SRC_DPP;
  vop3_raw.src1 = 256 + kSrc1;
  vop3_raw.vsrc0 = kSrc0;
  vop3_raw.dpp_ctrl = amdgpu::dpp::ROW_SHR1;
  vop3_raw.fi = 1;
  vop3_raw.bound_ctrl = 1;
  vop3_raw.bank_mask = 0xF;
  vop3_raw.row_mask = 0xF;
  wf->set_exec(kActiveExec);
  typename Traits::VCmpxEqU32Vop3 vop3_cmpx(
      reinterpret_cast<const typename Traits::MachineInst *>(&vop3_raw));
  vop3_cmpx.execute_impl(*wf);
  EXPECT_EQ(wf->exec(), kExpected);
}

template <typename Traits>
void wave32_generated_vcmpx_dpp_zeros_invalid_sources_preserves_exec_hi() {
  SCOPED_TRACE(Traits::name);
  ScopedIsaExecutionBackend execution_backend_scope{&Traits::backend()};
  amdgpu::GpuMemory mem(std::string(Traits::name) + "_dpp_vcmpx_wave32_exec_mask_mem");
  amdgpu::L2Cache l2(std::string(Traits::name) + "_dpp_vcmpx_wave32_exec_mask_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = Traits::arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create(
      std::string(Traits::name) + "_dpp_vcmpx_wave32_exec_mask_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 32u);

  constexpr uint64_t kOldExec = 0xA5A55A5AFFFF005BULL;
  constexpr uint64_t kOldVcc = 0x00000000000000A5ULL;
  wf->set_exec_raw(kOldExec);
  wf->set_vcc(kOldVcc);

  constexpr uint32_t kSrc0 = 4;
  constexpr uint32_t kSrc1 = 8;
  uint32_t vbase = wf->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    uint32_t src = 0x1000u + lane;
    uint32_t cmp = lane == 0 ? 0u : 0x1000u + lane - 1;
    cu->write_vgpr(vbase + kSrc0, lane, src);
    cu->write_vgpr(vbase + kSrc1, lane, cmp);
  }

  typename Traits::VopcVopDpp16MachineInst raw{};
  raw.src0 = amdgpu::SRC_DPP;
  raw.vsrc1 = kSrc1;
  raw.vsrc0 = kSrc0;
  raw.dpp_ctrl = amdgpu::dpp::ROW_SHR1;
  raw.fi = 1;
  raw.bound_ctrl = 0;
  raw.bank_mask = 0xF;
  raw.row_mask = 0xF;

  typename Traits::VCmpxEqU32Vopc inst(
      reinterpret_cast<const typename Traits::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  EXPECT_EQ(wf->vcc(), kOldVcc);
  EXPECT_EQ(wf->exec(), 0x00000000FFFE005AULL);
  EXPECT_EQ(wf->exec_raw(), 0xA5A55A5AFFFE005AULL);
}

template <typename Traits> void wave32_generated_vcmpx_preserves_exec_hi() {
  SCOPED_TRACE(Traits::name);
  ScopedIsaExecutionBackend execution_backend_scope{&Traits::backend()};
  amdgpu::GpuMemory mem(std::string(Traits::name) + "_vcmpx_wave32_exec_hi_mem");
  amdgpu::L2Cache l2(std::string(Traits::name) + "_vcmpx_wave32_exec_hi_l2");

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = Traits::arch;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create(std::string(Traits::name) + "_vcmpx_wave32_exec_hi_cu",
                                            cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 32u);
  wf->set_exec_raw(0xA5A55A5AFFFFFFFFULL);

  constexpr uint32_t kSrc0 = 4;
  constexpr uint32_t kSrc1 = 8;
  uint32_t vbase = wf->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vbase + kSrc0, lane, lane);
    cu->write_vgpr(vbase + kSrc1, lane, (lane & 4u) == 0 ? lane : lane + 1);
  }

  constexpr uint32_t kVgprSrcEncodingBase = 256;
  typename Traits::VopcMachineInst raw{};
  raw.src0 = kVgprSrcEncodingBase + kSrc0;
  raw.vsrc1 = kSrc1;

  typename Traits::VCmpxEqU32Vopc inst(
      reinterpret_cast<const typename Traits::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  EXPECT_EQ(wf->exec(), 0x0F0F0F0FULL);
  EXPECT_EQ(wf->exec_raw(), 0xA5A55A5A0F0F0F0FULL);
}

template <typename Traits> void unsupported_rdna_vopc_dpp_rejects() {
  SCOPED_TRACE(Traits::name);

  auto decoder = Decoder::create(Traits::arch);
  ASSERT_NE(decoder, nullptr);
  auto expect_rejection = [&](uint32_t src0) {
    typename Traits::Vop1VopDpp16MachineInst raw{};
    raw.src0 = src0;
    raw.op = Traits::vopc_opcode;
    raw.encoding = 62;
    EXPECT_TRUE(decode_fails(*decoder, reinterpret_cast<const uint32_t *>(&raw)));
  };

  expect_rejection(amdgpu::SRC_DPP);
  expect_rejection(amdgpu::SRC_DPP8_FI_0);
  expect_rejection(amdgpu::SRC_DPP8_FI_1);
}

template <typename Traits> void unsupported_cdna_vopc_dpp_rejects() {
  SCOPED_TRACE(Traits::name);

  typename Traits::Vop1VopDppMachineInst raw{};
  raw.src0 = amdgpu::SRC_DPP;
  raw.op = Traits::vopc_opcode;
  raw.encoding = 62;
  auto decoder = Decoder::create(Traits::arch);
  ASSERT_NE(decoder, nullptr);
  EXPECT_TRUE(decode_fails(*decoder, reinterpret_cast<const uint32_t *>(&raw)));
}

void cdna4_vop1_sdwa_availability_is_instruction_specific() {
  cdna4::Vop1VopSdwaMachineInst raw{};
  raw.src0 = amdgpu::SRC_SDWA;
  raw.vsrc0 = 4;
  raw.vdst = 8;
  raw.src0_sel = amdgpu::sdwa::DWORD;
  raw.dst_sel = amdgpu::sdwa::DWORD;
  raw.dst_unused = amdgpu::sdwa::UNUSED_PAD;

  raw.encoding = cdna4::encoding::kVop1 >> 2;
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);
  raw.op = cdna4::kVMovB32Vop1;
  EXPECT_FALSE(decode_fails(*decoder, reinterpret_cast<const uint32_t *>(&raw)));
  raw.op = cdna4::kVCvtF64I32Vop1;
  EXPECT_TRUE(decode_fails(*decoder, reinterpret_cast<const uint32_t *>(&raw)));
}

TEST(SdwaTest, Cdna4DisassemblesDestinationAndSourceAttributes) {
  cdna4::Vop1VopSdwaMachineInst raw{};
  raw.src0 = amdgpu::SRC_SDWA;
  raw.op = cdna4::kVFloorF32Vop1;
  raw.vdst = 0;
  raw.encoding = cdna4::encoding::kVop1 >> 2;
  raw.vsrc0 = 92;
  raw.dst_sel = amdgpu::sdwa::BYTE_0;
  raw.dst_unused = amdgpu::sdwa::UNUSED_PAD;
  raw.clamp = 1;
  raw.omod = 3;
  raw.src0_sel = amdgpu::sdwa::BYTE_0;

  const auto words = std::bit_cast<std::array<uint32_t, 2>>(raw);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->disassemble(), "v_floor_f32_sdwa v0, v92 clamp div:2 dst_sel:BYTE_0 "
                                 "dst_unused:UNUSED_PAD src0_sel:BYTE_0");
}

TEST(SdwaTest, Cdna4DisassemblesCompareDestinationAndSourceModifiers) {
  cdna4::VopcVopSdwaSdstEncMachineInst raw{};
  raw.src0 = amdgpu::SRC_SDWA;
  raw.vsrc1 = 1;
  raw.op = cdna4::kVCmpEqF32Vopc;
  raw.encoding = cdna4::encoding::kVopc >> 2;
  raw.vsrc0 = 0;
  raw.sdst = 4;
  raw.sd = 1;
  raw.src0_sel = amdgpu::sdwa::BYTE_0;
  raw.src0_neg = 1;
  raw.src0_abs = 1;
  raw.src1_sel = amdgpu::sdwa::DWORD;
  raw.src1_neg = 1;

  const auto words = std::bit_cast<std::array<uint32_t, 2>>(raw);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->disassemble(),
            "v_cmp_eq_f32_sdwa s[4:5], -|v0|, -v1 src0_sel:BYTE_0 src1_sel:DWORD");
  ASSERT_EQ(inst->num_dst_operands(), 1);
  EXPECT_EQ(inst->dst_operand(0)->to_register_ref(), (RegisterRef{RegClass::SGPR, 4, 2}));
}

TEST(SdwaTest, Cdna4DisassemblesImplicitCompareDestination) {
  cdna4::VopcVopSdwaSdstEncMachineInst raw{};
  raw.src0 = amdgpu::SRC_SDWA;
  raw.vsrc1 = 1;
  raw.op = cdna4::kVCmpEqF32Vopc;
  raw.encoding = cdna4::encoding::kVopc >> 2;
  raw.vsrc0 = 0;
  raw.sd = 0;
  raw.src0_sel = amdgpu::sdwa::DWORD;
  raw.src1_sel = amdgpu::sdwa::DWORD;

  const auto words = std::bit_cast<std::array<uint32_t, 2>>(raw);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->disassemble(), "v_cmp_eq_f32_sdwa vcc, v0, v1 src0_sel:DWORD src1_sel:DWORD");
}

TEST(SdwaTest, Cdna4DisassemblesBothVop2Sources) {
  cdna4::Vop2VopSdwaMachineInst raw{};
  raw.src0 = amdgpu::SRC_SDWA;
  raw.vsrc1 = 3;
  raw.vdst = 5;
  raw.op = cdna4::kVAddF32Vop2;
  raw.encoding = cdna4::encoding::kVop2;
  raw.vsrc0 = 2;
  raw.dst_sel = amdgpu::sdwa::DWORD;
  raw.dst_unused = amdgpu::sdwa::UNUSED_PAD;
  raw.src0_sel = amdgpu::sdwa::DWORD;
  raw.src0_neg = 1;
  raw.src0_abs = 1;
  raw.src1_sel = amdgpu::sdwa::BYTE_2;
  raw.src1_neg = 1;

  const auto words = std::bit_cast<std::array<uint32_t, 2>>(raw);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->disassemble(),
            "v_add_f32_sdwa v5, -|v2|, -v3 dst_sel:DWORD dst_unused:UNUSED_PAD "
            "src0_sel:DWORD src1_sel:BYTE_2");
}

TEST(SdwaTest, InvalidAttributeValuesAreExplicit) {
  EXPECT_EQ(amdgpu::sdwa::selection_name(7), "invalid(7)");
  EXPECT_EQ(amdgpu::sdwa::destination_unused_name(3), "invalid(3)");
}

TEST(DecodeSizeTest, Cdna4UsesOpcodeOperandCapabilitiesForLiteralSelectors) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);

  cdna4::SopcMachineInst set_gpr_idx{};
  set_gpr_idx.ssrc0 = 0;
  set_gpr_idx.ssrc1 = 255;
  set_gpr_idx.op = cdna4::kSSetGprIdxOnSopc;
  set_gpr_idx.encoding = cdna4::encoding::kSopc;
  const auto set_gpr_idx_words = std::bit_cast<std::array<uint32_t, 1>>(set_gpr_idx);
  std::unique_ptr<Instruction> set_gpr_idx_inst(decode_valid(*decoder, set_gpr_idx_words.data()));
  ASSERT_NE(set_gpr_idx_inst, nullptr);
  EXPECT_EQ(set_gpr_idx_inst->size(), sizeof(uint32_t));

  cdna4::Sop1MachineInst get_pc{};
  get_pc.ssrc0 = 255;
  get_pc.op = cdna4::kSGetPcB64Sop1;
  get_pc.sdst = 0;
  get_pc.encoding = cdna4::encoding::kSop1;
  const auto get_pc_words = std::bit_cast<std::array<uint32_t, 1>>(get_pc);
  std::unique_ptr<Instruction> get_pc_inst(decode_valid(*decoder, get_pc_words.data()));
  ASSERT_NE(get_pc_inst, nullptr);
  EXPECT_EQ(get_pc_inst->size(), sizeof(uint32_t));

  cdna4::Sop2MachineInst fork{};
  fork.ssrc0 = 255;
  fork.ssrc1 = 255;
  fork.op = cdna4::kSCbranchGForkSop2;
  fork.encoding = cdna4::encoding::kSop2 >> 7;
  const std::array fork_words{std::bit_cast<uint32_t>(fork), 0x100u};
  EXPECT_TRUE(decoder->decode_window(std::span{fork_words}.first<1>()).failed());
  auto fork_inst = decoder->decode_window(fork_words);
  ASSERT_TRUE(fork_inst.succeeded());
  EXPECT_EQ(fork_inst.value()->size(), sizeof(fork_words));

  cdna4::Vop1MachineInst v_nop{};
  v_nop.src0 = 255;
  v_nop.op = cdna4::kVNopVop1;
  v_nop.encoding = cdna4::encoding::kVop1 >> 2;
  const auto v_nop_words = std::bit_cast<std::array<uint32_t, 1>>(v_nop);
  std::unique_ptr<Instruction> v_nop_inst(decode_valid(*decoder, v_nop_words.data()));
  ASSERT_NE(v_nop_inst, nullptr);
  EXPECT_EQ(v_nop_inst->size(), sizeof(uint32_t));

  cdna4::Sop1MachineInst scalar_literal{};
  scalar_literal.ssrc0 = 255;
  scalar_literal.op = cdna4::kSNotB32Sop1;
  scalar_literal.sdst = 0;
  scalar_literal.encoding = cdna4::encoding::kSop1;
  const std::array<uint32_t, 2> scalar_literal_words = {std::bit_cast<uint32_t>(scalar_literal),
                                                        0x12345678u};
  std::unique_ptr<Instruction> scalar_literal_inst(
      decode_valid(*decoder, scalar_literal_words.data()));
  ASSERT_NE(scalar_literal_inst, nullptr);
  EXPECT_EQ(scalar_literal_inst->size(), sizeof(scalar_literal_words));
}

void cdna4_unsupported_sdwa_decode_halts_wave() {
  cdna4::Vop1VopSdwaMachineInst raw{};
  raw.src0 = amdgpu::SRC_SDWA;
  raw.op = cdna4::kVCvtF64I32Vop1;
  raw.vsrc0 = 4;
  raw.vdst = 8;
  raw.encoding = cdna4::encoding::kVop1 >> 2;
  raw.src0_sel = amdgpu::sdwa::DWORD;
  raw.dst_sel = amdgpu::sdwa::DWORD;
  raw.dst_unused = amdgpu::sdwa::UNUSED_PAD;

  static_assert(sizeof(raw) == 2 * sizeof(uint32_t));
  const auto encoded = std::bit_cast<std::array<uint32_t, 2>>(raw);
  const std::array<uint32_t, 4> words{encoded[0], encoded[1], 0, 0};

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);
  EXPECT_TRUE(decode_fails(*decoder, words.data()));

  amdgpu::GpuMemory mem("cdna4_unsupported_sdwa_mem");
  amdgpu::L2Cache l2("cdna4_unsupported_sdwa_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create("cdna4_unsupported_sdwa_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  for (uint32_t index = 0; index < words.size(); ++index) {
    mem.write32(index * sizeof(uint32_t), words[index]);
  }

  static_cast<void>(cu->step());
  EXPECT_TRUE(wf->is_halted());
}

template <typename Raw> void rdna4_vop3_dpp_marker_is_instruction_specific(uint32_t marker) {
  Raw raw{};
  raw.src0 = marker;
  raw.op = rdna4::kVAddF32Vop3;
  raw.encoding = rdna4::encoding::kVop3 >> 3;
  raw.vsrc0 = 4;
  raw.src1 = 5;
  raw.vdst = 8;

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  EXPECT_FALSE(decode_fails(*decoder, reinterpret_cast<const uint32_t *>(&raw)));
  raw.op = rdna4::kVAddF64Vop3;
  EXPECT_TRUE(decode_fails(*decoder, reinterpret_cast<const uint32_t *>(&raw)));
}

template <typename Raw> void rdna4_vop3p_dpp_marker_is_unsupported(uint32_t marker) {
  Raw raw{};
  raw.src0 = marker;
  raw.op = rdna4::kVPkAddF16Vop3p;
  raw.encoding = rdna4::encoding::kVop3p >> 1;
  raw.vsrc0 = 4;
  raw.src1 = 5;
  raw.vdst = 8;
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  EXPECT_TRUE(decode_fails(*decoder, reinterpret_cast<const uint32_t *>(&raw)));
}

void rdna4_vop3_dpp_availability_is_instruction_specific() {
  rdna4_vop3_dpp_marker_is_instruction_specific<rdna4::Vop3VopDpp16MachineInst>(amdgpu::SRC_DPP);
  rdna4_vop3_dpp_marker_is_instruction_specific<rdna4::Vop3VopDpp8MachineInst>(
      amdgpu::SRC_DPP8_FI_0);
  rdna4_vop3p_dpp_marker_is_unsupported<rdna4::Vop3pVopDpp16MachineInst>(amdgpu::SRC_DPP);
  rdna4_vop3p_dpp_marker_is_unsupported<rdna4::Vop3pVopDpp8MachineInst>(amdgpu::SRC_DPP8_FI_0);
}

TEST(DppPermuteTest, CdnaGeneratedVop1UsesSharedRowBroadcast) {
  cdna_generated_vop1_uses_shared_row_broadcast<Cdna1DppTraits>();
  cdna_generated_vop1_uses_shared_row_broadcast<Cdna2DppTraits>();
  cdna_generated_vop1_uses_shared_row_broadcast<Cdna3DppTraits>();
  cdna_generated_vop1_uses_shared_row_broadcast<Cdna4DppTraits>();
}

TEST(DppPermuteTest, CdnaGeneratedVop1DppWriteMaskHonorsBoundCtrl) {
  cdna_generated_vop1_dpp_write_mask_honors_bound_ctrl<Cdna1DppTraits>();
  cdna_generated_vop1_dpp_write_mask_honors_bound_ctrl<Cdna2DppTraits>();
  cdna_generated_vop1_dpp_write_mask_honors_bound_ctrl<Cdna3DppTraits>();
  cdna_generated_vop1_dpp_write_mask_honors_bound_ctrl<Cdna4DppTraits>();
}

TEST(DppPermuteTest, CdnaVopcDppRejectsUnsupported) {
  unsupported_cdna_vopc_dpp_rejects<Cdna1DppTraits>();
  unsupported_cdna_vopc_dpp_rejects<Cdna2DppTraits>();
  unsupported_cdna_vopc_dpp_rejects<Cdna3DppTraits>();
  unsupported_cdna_vopc_dpp_rejects<Cdna4DppTraits>();
}

TEST(DppPermuteTest, Cdna4Vop1SdwaAvailabilityIsInstructionSpecific) {
  cdna4_vop1_sdwa_availability_is_instruction_specific();
}

TEST(DppPermuteTest, Cdna4UnsupportedSdwaDecodeHaltsWave) {
  cdna4_unsupported_sdwa_decode_halts_wave();
}

TEST(DppPermuteTest, Rdna4Vop3DppAvailabilityIsInstructionSpecific) {
  rdna4_vop3_dpp_availability_is_instruction_specific();
}

TEST(DppPermuteTest, RdnaGeneratedVop1DppWriteMaskHonorsBoundCtrl) {
  wave32_generated_vop1_dpp_write_mask_honors_bound_ctrl<Rdna1DppTraits>();
  wave32_generated_vop1_dpp_write_mask_honors_bound_ctrl<Rdna2DppTraits>();
  wave32_generated_vop1_dpp_write_mask_honors_bound_ctrl<Rdna3DppTraits>();
  wave32_generated_vop1_dpp_write_mask_honors_bound_ctrl<Rdna3_5DppTraits>();
  wave32_generated_vop1_dpp_write_mask_honors_bound_ctrl<Rdna4DppTraits>();
}

TEST(DppPermuteTest, Rdna4GeneratedVop1Dpp64RejectsDpp) {
  rdna4::Vop1VopDpp16MachineInst raw{};
  raw.src0 = amdgpu::SRC_DPP;
  raw.op = rdna4::kVCvtF64I32Vop1;
  raw.encoding = 63;
  raw.dpp_ctrl = amdgpu::dpp::ROW_SELECT_BASE;
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  EXPECT_TRUE(decoder->decode(reinterpret_cast<const uint32_t *>(&raw)).failed());
}

TEST(DppPermuteTest, Rdna4GeneratedDppOwnershipFollowsLogicalSource) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);

  rdna4::Vop1VopDpp16MachineInst vop1{};
  vop1.src0 = amdgpu::SRC_DPP;
  vop1.op = rdna4::kVNopVop1;
  vop1.encoding = 63;
  EXPECT_TRUE(decoder->decode(reinterpret_cast<const uint32_t *>(&vop1)).succeeded());

  rdna4::Vop2VopDpp16MachineInst vop2{};
  vop2.src0 = amdgpu::SRC_DPP;
  vop2.op = rdna4::kVFmamkF32Vop2;
  EXPECT_TRUE(decoder->decode(reinterpret_cast<const uint32_t *>(&vop2)).failed());

  rdna4::Vop3VopDpp16MachineInst vop3{};
  vop3.src0 = amdgpu::SRC_DPP;
  vop3.op = rdna4::kVMulLoU32Vop3;
  vop3.encoding = 53;
  EXPECT_TRUE(decoder->decode(reinterpret_cast<const uint32_t *>(&vop3)).failed());

  rdna4::VopcVopDpp16MachineInst vopc{};
  vopc.src0 = amdgpu::SRC_DPP;
  vopc.op = rdna4::kVCmpEqF64Vopc;
  vopc.encoding = 62;
  EXPECT_TRUE(decoder->decode(reinterpret_cast<const uint32_t *>(&vopc)).failed());

  rdna4::Vop3pVopDpp16MachineInst vop3p{};
  vop3p.src0 = amdgpu::SRC_DPP;
  vop3p.op = rdna4::kVPkAddU16Vop3p;
  vop3p.encoding = 204;
  EXPECT_TRUE(decoder->decode(reinterpret_cast<const uint32_t *>(&vop3p)).failed());
}

TEST(DppPermuteTest, Rdna4GeneratedAllowsIndependentDppOpsel) {
  auto make_vop3 = [](uint32_t opsel) {
    rdna4::Vop3VopDpp16MachineInst raw{};
    raw.src0 = amdgpu::SRC_DPP;
    raw.op = rdna4::kVAddF16Vop3;
    raw.encoding = 53;
    raw.dpp_ctrl = amdgpu::dpp::ROW_SELECT_BASE;
    raw.opsel = opsel;
    return raw;
  };
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  auto vop3_low = make_vop3(0x0);
  auto vop3_high = make_vop3(0xB); // dst/src0/src1 all select high halves.
  auto vop3_mixed = make_vop3(0x9);
  EXPECT_TRUE(decoder->decode(reinterpret_cast<const uint32_t *>(&vop3_low)).succeeded());
  EXPECT_TRUE(decoder->decode(reinterpret_cast<const uint32_t *>(&vop3_high)).succeeded());
  EXPECT_TRUE(decoder->decode(reinterpret_cast<const uint32_t *>(&vop3_mixed)).succeeded());

  auto make_vop3p = [](uint32_t opsel, uint32_t opsel_hi) {
    rdna4::Vop3pVopDpp16MachineInst raw{};
    raw.src0 = amdgpu::SRC_DPP;
    raw.op = rdna4::kVFmaMixF32Vop3p;
    raw.encoding = 204;
    raw.dpp_ctrl = amdgpu::dpp::ROW_SELECT_BASE;
    raw.opsel = opsel;
    raw.opsel_hi = opsel_hi & 0x3;
    raw.opsel_hi_2 = opsel_hi >> 2;
    return raw;
  };
  auto vop3p_aligned = make_vop3p(0x0, 0x7);
  auto vop3p_mixed_low = make_vop3p(0x1, 0x7);
  auto vop3p_mixed_high = make_vop3p(0x0, 0x3);
  EXPECT_TRUE(decoder->decode(reinterpret_cast<const uint32_t *>(&vop3p_aligned)).succeeded());
  EXPECT_TRUE(decoder->decode(reinterpret_cast<const uint32_t *>(&vop3p_mixed_low)).succeeded());
  EXPECT_TRUE(decoder->decode(reinterpret_cast<const uint32_t *>(&vop3p_mixed_high)).succeeded());
}

TEST(DppPermuteTest, Rdna4GeneratedVop1F64PreservesInactiveDestination) {
  rdna4_generated_vop1_64_preserves_inactive_destination();
}

TEST(DppPermuteTest, Cdna2BroadcastsDoublePrecisionOperationsWithinRows) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna2);
  ASSERT_NE(decoder, nullptr);
  // LLVM gfx90a encodings. CVT has a 32-bit source and 64-bit destination,
  // RCP is absent from the XML DPP alternates, and FMAC is a VOP2 operation.
  for (uint32_t opcode : {0x7e0420fau, 0x7e044afau, 0x080008fau}) {
    for (uint32_t lane = 0; lane < 16; ++lane) {
      const std::array words{opcode, 0xff015004u | (lane << 8)};
      EXPECT_TRUE(decoder->decode_window(words).succeeded()) << std::hex << opcode;
    }
    const std::array shift{opcode, 0xff011104u};
    EXPECT_TRUE(decoder->decode_window(shift).failed()) << std::hex << opcode;
  }

  amdgpu::GpuMemory memory("gfx90a_dpp_fp64_memory");
  amdgpu::L2Cache cache("gfx90a_dpp_fp64_l2");
  amdgpu::ComputeUnitCore::Config config{};
  config.arch = rocjitsu::IsaFamily::Cdna2;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 106;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("gfx90a_dpp_fp64", config, &memory, &cache);
  ASSERT_NE(cu, nullptr);
  auto *wave = cu->dispatch_wf(0, 0, config.sgprs_per_wf, config.vgprs_per_wf);
  ASSERT_NE(wave, nullptr);
  const auto base = wave->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < 64; ++lane) {
    cu->write_vgpr(base + 4, lane, std::bit_cast<uint32_t>(1.5f + lane));
  }
  wave->set_exec(~uint64_t{0});
  // v_cvt_f64_f32_dpp v[2:3], v4 row_newbcast:7
  const std::array words{0x7e0420fau, 0xff015704u};
  auto instruction = decoder->decode_window(words);
  ASSERT_TRUE(instruction.succeeded());
  ASSERT_TRUE(cu->execute_instruction(instruction.value().get(), *wave).succeeded());
  for (uint32_t lane = 0; lane < 64; ++lane) {
    const uint64_t value =
        (uint64_t{cu->read_vgpr(base + 3, lane)} << 32) | cu->read_vgpr(base + 2, lane);
    EXPECT_EQ(std::bit_cast<double>(value), 1.5 + ((lane & ~15u) + 7));
  }
  wave->halt();
}

TEST(DppPermuteTest, Cdna4GeneratedVop1Dpp64InputPermutesBothWords) {
  generated_vop1_dpp64_input_permutes_both_words<Cdna4DppTraits>();
}

TEST(DppPermuteTest, Cdna3And4GeneratedVop1Dpp64AcceptOnlyRowSelectControls) {
  auto check_cdna3 = [](uint32_t dpp_ctrl, bool legal) {
    cdna3::Vop1VopDppMachineInst raw{};
    raw.src0 = amdgpu::SRC_DPP;
    raw.op = cdna3::kVMovB64Vop1;
    raw.encoding = 63;
    raw.dpp_ctrl = dpp_ctrl;
    auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna3);
    ASSERT_NE(decoder, nullptr);
    EXPECT_EQ(decoder->decode(reinterpret_cast<const uint32_t *>(&raw)).succeeded(), legal);
  };
  auto check_cdna4 = [](uint32_t dpp_ctrl, bool legal) {
    cdna4::Vop1VopDppMachineInst raw{};
    raw.src0 = amdgpu::SRC_DPP;
    raw.op = cdna4::kVMovB64Vop1;
    raw.encoding = 63;
    raw.dpp_ctrl = dpp_ctrl;
    auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
    ASSERT_NE(decoder, nullptr);
    EXPECT_EQ(decoder->decode(reinterpret_cast<const uint32_t *>(&raw)).succeeded(), legal);
  };

  check_cdna3(amdgpu::dpp::ROW_SELECT_BASE + 7, true);
  check_cdna3(0x1Bu, false); // DPP_QUAD_PERM
  check_cdna3(amdgpu::dpp::WF_SHL1, false);
  check_cdna4(amdgpu::dpp::ROW_SELECT_BASE + 7, true);
  check_cdna4(0x1Bu, false); // DPP_QUAD_PERM
  check_cdna4(amdgpu::dpp::WF_SHL1, false);
}

template <typename RawInst>
void expect_legacy_dpp_opcode_result(rocjitsu::IsaFamily arch, uint32_t opcode, uint32_t encoding,
                                     bool rejected = true) {
  std::array<uint32_t, 3> words{};
  auto *raw = reinterpret_cast<RawInst *>(words.data());
  raw->src0 = amdgpu::SRC_DPP;
  raw->op = opcode;
  raw->encoding = encoding;
  auto decoder = Decoder::create(arch);
  ASSERT_NE(decoder, nullptr);
  EXPECT_EQ(decoder->decode(words.data()).failed(), rejected);
}

TEST(DppPermuteTest, LegacyGeneratedDppOwnershipFollowsLogicalSource) {
  expect_legacy_dpp_opcode_result<cdna1::Vop1VopDppMachineInst>(rocjitsu::IsaFamily::Cdna1,
                                                                cdna1::kVCvtI32F64Vop1, 63);
  expect_legacy_dpp_opcode_result<cdna2::Vop1VopDppMachineInst>(rocjitsu::IsaFamily::Cdna2,
                                                                cdna2::kVReadfirstlaneB32Vop1, 63);
  expect_legacy_dpp_opcode_result<cdna3::Vop1VopDppMachineInst>(rocjitsu::IsaFamily::Cdna3,
                                                                cdna3::kVSwapB32Vop1, 63);
  expect_legacy_dpp_opcode_result<cdna3::Vop1VopDppMachineInst>(rocjitsu::IsaFamily::Cdna3,
                                                                cdna3::kVCvtI32F64Vop1, 63);
  expect_legacy_dpp_opcode_result<cdna4::Vop1VopDppMachineInst>(rocjitsu::IsaFamily::Cdna4,
                                                                cdna4::kVClrexcpVop1, 63, false);
  expect_legacy_dpp_opcode_result<cdna4::Vop1VopDppMachineInst>(rocjitsu::IsaFamily::Cdna4,
                                                                cdna4::kVCvtI32F64Vop1, 63);
  expect_legacy_dpp_opcode_result<rdna1::Vop2VopDpp16MachineInst>(rocjitsu::IsaFamily::Rdna1,
                                                                  rdna1::kVMadmkF32Vop2, 0);
  expect_legacy_dpp_opcode_result<rdna2::VopcMachineInst>(rocjitsu::IsaFamily::Rdna2,
                                                          rdna2::kVCmpEqF64Vopc, 62);
}

TEST(DppPermuteTest, Gfx1250GeneratedVop1DppWriteMaskHonorsBoundCtrl) {
  ScopedIsaExecutionBackend execution_backend_scope{&cdna5::execution_backend()};
  wave32_generated_vop1_dpp_write_mask_honors_bound_ctrl<Gfx1250DppTraits>();
}

TEST(DppPermuteTest, Gfx1250GeneratedVop1Dpp64PreservesMaskedDestination) {
  ScopedIsaExecutionBackend execution_backend_scope{&cdna5::execution_backend()};
  generated_vop1_dpp64_preserves_masked_destination<Gfx1250DppTraits>();
}

TEST(DppPermuteTest, Gfx1250GeneratedVop1Dpp64InputPermutesBothWords) {
  ScopedIsaExecutionBackend execution_backend_scope{&cdna5::execution_backend()};
  generated_vop1_dpp64_input_permutes_both_words<Gfx1250DppTraits>();
}
TEST(DppPermuteTest, RdnaGeneratedVop1Dpp16FetchInactiveUsesFi) {
  wave32_generated_vop1_dpp16_fetch_inactive_uses_fi<Rdna1DppTraits>();
  wave32_generated_vop1_dpp16_fetch_inactive_uses_fi<Rdna2DppTraits>();
  wave32_generated_vop1_dpp16_fetch_inactive_uses_fi<Rdna3DppTraits>();
  wave32_generated_vop1_dpp16_fetch_inactive_uses_fi<Rdna3_5DppTraits>();
  wave32_generated_vop1_dpp16_fetch_inactive_uses_fi<Rdna4DppTraits>();
}

TEST(DppPermuteTest, Gfx1250GeneratedVop1Dpp16FetchInactiveUsesFi) {
  ScopedIsaExecutionBackend execution_backend_scope{&cdna5::execution_backend()};
  wave32_generated_vop1_dpp16_fetch_inactive_uses_fi<Gfx1250DppTraits>();
}

TEST(DppPermuteTest, RdnaGeneratedVop1Dpp16InactiveSourceUsesArchitecturePolicy) {
  wave32_generated_vop1_dpp16_fi_zero_obeys_arch_bound_ctrl<Rdna1DppTraits>();
  wave32_generated_vop1_dpp16_fi_zero_obeys_arch_bound_ctrl<Rdna2DppTraits>();
  wave32_generated_vop1_dpp16_fi_zero_obeys_arch_bound_ctrl<Rdna3DppTraits>();
  wave32_generated_vop1_dpp16_fi_zero_obeys_arch_bound_ctrl<Rdna3_5DppTraits>();
  wave32_generated_vop1_dpp16_fi_zero_obeys_arch_bound_ctrl<Rdna4DppTraits>();
}

TEST(DppPermuteTest, Gfx1250GeneratedVop1Dpp16InactiveSourceUsesArchitecturePolicy) {
  ScopedIsaExecutionBackend execution_backend_scope{&cdna5::execution_backend()};
  wave32_generated_vop1_dpp16_fi_zero_obeys_arch_bound_ctrl<Gfx1250DppTraits>();
}

TEST(DppPermuteTest, Rdna4GeneratedVop1Dpp16Wave64FetchInactiveUsesUpperExecBit) {
  rdna4_wave64_generated_vop1_dpp16_fetch_inactive_uses_upper_exec_bit();
}

TEST(DppPermuteTest, Rdna4GeneratedVop1Dpp8Wave64FetchInactiveUsesUpperExecBit) {
  rdna4_wave64_generated_vop1_dpp8_fetch_inactive_uses_upper_exec_bit();
}

TEST(DppPermuteTest, Rdna4GeneratedDppComparesMaskWave64UpperResults) {
  rdna4_wave64_generated_dpp_compares_mask_upper_results();
}

TEST(DppPermuteTest, Rdna4GeneratedVop2DppInactiveSourcePreservesDestination) {
  rdna4_generated_vop2_dpp_inactive_source_preserves_destination();
}

TEST(DppPermuteTest, Rdna4GeneratedVop2DppCarryMasks) {
  generated_vop2_dpp_carry_masks<Rdna4DppTraits>();
}

TEST(DppPermuteTest, Gfx1250GeneratedVop2DppCarryMasks) {
  generated_vop2_dpp_carry_masks<Gfx1250DppTraits>();
}

TEST(DppPermuteTest, Cdna4GeneratedVop2DppCarryMasks) {
  generated_vop2_dpp_carry_masks<Cdna4DppTraits>();
}

TEST(DppPermuteTest, RdnaGeneratedVop1Dpp8FetchInactiveUsesFi) {
  wave32_generated_vop1_dpp8_fetch_inactive_uses_fi<Rdna1DppTraits>();
  wave32_generated_vop1_dpp8_fetch_inactive_uses_fi<Rdna2DppTraits>();
  wave32_generated_vop1_dpp8_fetch_inactive_uses_fi<Rdna3DppTraits>();
  wave32_generated_vop1_dpp8_fetch_inactive_uses_fi<Rdna3_5DppTraits>();
  wave32_generated_vop1_dpp8_fetch_inactive_uses_fi<Rdna4DppTraits>();
}

TEST(DppPermuteTest, Gfx1250GeneratedVop1Dpp8FetchInactiveUsesFi) {
  ScopedIsaExecutionBackend execution_backend_scope{&cdna5::execution_backend()};
  wave32_generated_vop1_dpp8_fetch_inactive_uses_fi<Gfx1250DppTraits>();
}

TEST(DppPermuteTest, RdnaGeneratedVopcDppInvalidSourceBc0ZerosResult) {
  wave32_generated_vopc_dpp_invalid_source_bc0_zeros_result<Rdna3DppTraits>();
  wave32_generated_vopc_dpp_invalid_source_bc0_zeros_result<Rdna3_5DppTraits>();
  wave32_generated_vopc_dpp_invalid_source_bc0_zeros_result<Rdna4DppTraits>();
}

TEST(DppPermuteTest, Gfx1250GeneratedVopcDppInvalidSourceBc0ZerosResult) {
  ScopedIsaExecutionBackend execution_backend_scope{&cdna5::execution_backend()};
  wave32_generated_vopc_dpp_invalid_source_bc0_zeros_result<Gfx1250DppTraits>();
}

TEST(DppPermuteTest, RdnaGeneratedVopcDppZerosMaskedCompareBits) {
  wave32_generated_vopc_dpp_zeros_masked_compare_bits<Rdna3DppTraits>();
  wave32_generated_vopc_dpp_zeros_masked_compare_bits<Rdna3_5DppTraits>();
  wave32_generated_vopc_dpp_zeros_masked_compare_bits<Rdna4DppTraits>();
}

TEST(DppPermuteTest, Gfx1250GeneratedVopcDppZerosMaskedCompareBits) {
  ScopedIsaExecutionBackend execution_backend_scope{&cdna5::execution_backend()};
  wave32_generated_vopc_dpp_zeros_masked_compare_bits<Gfx1250DppTraits>();
}

TEST(DppPermuteTest, RdnaGeneratedVop3DppMasksActualCompareDestination) {
  wave32_generated_vop3_dpp_masks_actual_compare_destination<Rdna3DppTraits>();
  wave32_generated_vop3_dpp_masks_actual_compare_destination<Rdna3_5DppTraits>();
  wave32_generated_vop3_dpp_masks_actual_compare_destination<Rdna4DppTraits>();
}

TEST(DppPermuteTest, Gfx1250GeneratedVop3DppMasksActualCompareDestination) {
  ScopedIsaExecutionBackend execution_backend_scope{&cdna5::execution_backend()};
  wave32_generated_vop3_dpp_masks_actual_compare_destination<Gfx1250DppTraits>();
}

TEST(DppPermuteTest, RdnaGeneratedLegalVop3pDppMasksVgprDestination) {
  wave32_generated_legal_vop3p_dpp_masks_vgpr_destination<Rdna3DppTraits>();
  wave32_generated_legal_vop3p_dpp_masks_vgpr_destination<Rdna3_5DppTraits>();
  wave32_generated_legal_vop3p_dpp_masks_vgpr_destination<Rdna4DppTraits>();
}

TEST(DppPermuteTest, Gfx1250GeneratedLegalVop3pDppMasksVgprDestination) {
  ScopedIsaExecutionBackend execution_backend_scope{&cdna5::execution_backend()};
  wave32_generated_legal_vop3p_dpp_masks_vgpr_destination<Gfx1250DppTraits>();
}

TEST(DppPermuteTest, RdnaGeneratedVop3SdstDppMasksVectorAndScalarDestinations) {
  wave32_generated_vop3_sdst_dpp_masks_vector_and_scalar_destinations<Rdna3DppTraits>();
  wave32_generated_vop3_sdst_dpp_masks_vector_and_scalar_destinations<Rdna3_5DppTraits>();
  wave32_generated_vop3_sdst_dpp_masks_vector_and_scalar_destinations<Rdna4DppTraits>();
}

TEST(DppPermuteTest, Rdna4CompactDpp16RetainsSourceModifiers) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  auto check = [&](std::array<uint32_t, 2> words, std::string_view operands) {
    auto inst = decoder->decode_window(words);
    ASSERT_TRUE(inst.succeeded());
    EXPECT_EQ(inst.value()->disassemble(),
              std::string(operands) + " quad_perm:[0,1,2,3] row_mask:0xf bank_mask:0xf");
  };
  check({0x060004fa, 0xff70e401}, "v_add_f32_dpp v0, -|v1|, -v2");
  check({0x640004fa, 0xff90e481}, "v_add_f16_dpp v0.l, -v1.h, |v2.l|");
  check({0x7e0066fa, 0xff20e401}, "v_sqrt_f32_dpp v0, |v1|");
  check({0x7c0404fa, 0xff10e481}, "v_cmp_eq_f16 -v1.h, v2.l");
}

TEST(DppPermuteTest, Gfx1250GeneratedVop3SdstDppMasksVectorAndScalarDestinations) {
  ScopedIsaExecutionBackend execution_backend_scope{&cdna5::execution_backend()};
  wave32_generated_vop3_sdst_dpp_masks_vector_and_scalar_destinations<Gfx1250DppTraits>();
}

TEST(DppPermuteTest, ReverseShiftsRouteTheValueBeforeGfx11AndTheAmountFromGfx11) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3,
        rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    SCOPED_TRACE(arch);
    const bool cdna4 = arch == rocjitsu::IsaFamily::Cdna4;
    const bool rdna2 = arch == rocjitsu::IsaFamily::Rdna2;
    amdgpu::GpuMemory memory("shift_memory");
    amdgpu::L2Cache l2("shift_l2");
    amdgpu::ComputeUnitCore::Config config{};
    config.arch = arch;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 32;
    config.lds_size_kb = 64;
    auto cu = amdgpu::ComputeUnitCore::create("shift_cu", config, &memory, &l2);
    ASSERT_NE(cu, nullptr);
    auto *wf = cu->dispatch_wf(0, 0, 104, 32, cdna4 ? 64 : 32);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(0x6); // Lanes 1 and 2 are active. ROW_SHL1 routes lane 2 to lane 1.
    const auto base = wf->vgpr_alloc().base;
    cu->write_vgpr(base + 4, 1, 2);
    cu->write_vgpr(base + 4, 2, 3);
    cu->write_vgpr(base + 8, 1, 0x80008100u);
    cu->write_vgpr(base + 8, 2, 0x80008200u);
    auto decoder = Decoder::create(arch);
    auto check = [&](uint32_t word0, uint32_t expected, uint32_t mask = ~0u) {
      const std::array<uint32_t, 2> words{word0, 0xff090104}; // row_shl:1 bound_ctrl:1
      auto inst = decoder->decode_window(words);
      ASSERT_TRUE(inst.succeeded());
      ASSERT_TRUE(cu->execute_instruction(inst.value().get(), *wf).succeeded());
      EXPECT_EQ(cu->read_vgpr(base + 12, 1) & mask, expected) << inst.value()->mnemonic();
    };
    // The RDNA and CDNA encodings differ for each VOP2 base opcode.
    if (cdna4) {
      check(0x241810fa, 0x00020800u); // LSHLREV_B32
      check(0x201810fa, 0x20002080u); // LSHRREV_B32
      check(0x221810fa, 0xe0002080u); // ASHRREV_I32
      check(0x541810fa, 0x0800u, 0xffffu);
      check(0x561810fa, 0x2080u, 0xffffu);
      check(0x581810fa, 0xe080u, 0xffffu);
    } else if (rdna2) {
      check(0x341810fa, 0x00020800u);
      check(0x2c1810fa, 0x20002080u);
      check(0x301810fa, 0xe0002080u);
    } else {
      check(0x301810fa, 0x00040800u);
      check(0x321810fa, 0x10001020u);
      check(0x341810fa, 0xf0001020u);
    }
  }
}

TEST(DppPermuteTest, GeneratedDppInstructionReuseReadsCurrentSource) {
  generated_dpp_instruction_reuse_reads_current_source<Cdna1DppTraits>();
  generated_dpp_instruction_reuse_reads_current_source<Cdna2DppTraits>();
  generated_dpp_instruction_reuse_reads_current_source<Cdna3DppTraits>();
  generated_dpp_instruction_reuse_reads_current_source<Cdna4DppTraits>();
  generated_dpp_instruction_reuse_reads_current_source<Rdna1DppTraits>();
  generated_dpp_instruction_reuse_reads_current_source<Rdna2DppTraits>();
  generated_dpp_instruction_reuse_reads_current_source<Rdna3DppTraits>();
  generated_dpp_instruction_reuse_reads_current_source<Rdna3_5DppTraits>();
  generated_dpp_instruction_reuse_reads_current_source<Rdna4DppTraits>();
  {
    ScopedIsaExecutionBackend execution_backend_scope{&cdna5::execution_backend()};
    generated_dpp_instruction_reuse_reads_current_source<Gfx1250DppTraits>();
  }
}

TEST(DppPermuteTest, RdnaGeneratedBc1CompareFamiliesClearStaleBits) {
  wave32_generated_bc1_compare_families_clear_stale_bits<Rdna3DppTraits>();
  wave32_generated_bc1_compare_families_clear_stale_bits<Rdna3_5DppTraits>();
  wave32_generated_bc1_compare_families_clear_stale_bits<Rdna4DppTraits>();
}

TEST(DppPermuteTest, Gfx1250GeneratedBc1CompareFamiliesClearStaleBits) {
  ScopedIsaExecutionBackend execution_backend_scope{&cdna5::execution_backend()};
  wave32_generated_bc1_compare_families_clear_stale_bits<Gfx1250DppTraits>();
}

TEST(DppPermuteTest, RdnaGeneratedVcmpxDppZerosInvalidSourcesPreservesExecHi) {
  wave32_generated_vcmpx_dpp_zeros_invalid_sources_preserves_exec_hi<Rdna3DppTraits>();
  wave32_generated_vcmpx_dpp_zeros_invalid_sources_preserves_exec_hi<Rdna3_5DppTraits>();
  wave32_generated_vcmpx_dpp_zeros_invalid_sources_preserves_exec_hi<Rdna4DppTraits>();
}

TEST(DppPermuteTest, Gfx1250GeneratedVcmpxDppZerosInvalidSourcesPreservesExecHi) {
  ScopedIsaExecutionBackend execution_backend_scope{&cdna5::execution_backend()};
  wave32_generated_vcmpx_dpp_zeros_invalid_sources_preserves_exec_hi<Gfx1250DppTraits>();
}

TEST(ExecMaskTest, RdnaGeneratedVcmpxWave32PreservesExecHi) {
  ScopedIsaExecutionBackend execution_backend_scope{&cdna5::execution_backend()};
  wave32_generated_vcmpx_preserves_exec_hi<Rdna1DppTraits>();
  wave32_generated_vcmpx_preserves_exec_hi<Rdna2DppTraits>();
  wave32_generated_vcmpx_preserves_exec_hi<Rdna3DppTraits>();
  wave32_generated_vcmpx_preserves_exec_hi<Rdna3_5DppTraits>();
  wave32_generated_vcmpx_preserves_exec_hi<Rdna4DppTraits>();
  wave32_generated_vcmpx_preserves_exec_hi<Gfx1250DppTraits>();
}

TEST(DppPermuteTest, Rdna1AndRdna2QuadComparesMatchHardware) {
  for (auto arch : {IsaFamily::Rdna1, IsaFamily::Rdna2}) {
    for (uint32_t width : {32u, 64u}) {
      SCOPED_TRACE(::testing::Message() << arch << " wave" << width);
      amdgpu::GpuMemory memory("memory");
      amdgpu::L2Cache l2("l2");
      amdgpu::ComputeUnitCore::Config config{};
      config.arch = arch;
      config.num_wf_slots = 1;
      config.sgprs_per_wf = 128;
      config.vgprs_per_wf = 32;
      config.lds_size_kb = 64;
      auto cu = amdgpu::ComputeUnitCore::create("cu", config, &memory, &l2);
      ASSERT_NE(cu, nullptr);
      auto *wave = cu->dispatch_wf(0, 0, 32, 8, width);
      ASSERT_NE(wave, nullptr);
      const auto base = wave->vgpr_alloc().base;
      for (unsigned lane = 0; lane < width; ++lane) {
        cu->write_vgpr(base, lane, lane);
        cu->write_vgpr(base + 1, lane, lane ^ (lane >> 5));
        // Different high words detect a compare that accidentally consumes all 32 bits.
        cu->write_vgpr(base + 3, lane, 0x10000u | lane);
        cu->write_vgpr(base + 5, lane, 0x20000u | (lane & ~3u) | (lane >> 5));
      }
      auto decoder = Decoder::create(arch);
      auto check = [&](std::array<uint32_t, 2> words, uint64_t expected) {
        EXPECT_TRUE(decoder->decode_window(std::span(words).first(1)).failed());
        auto inst = decoder->decode_window(words);
        ASSERT_TRUE(inst.succeeded());
        wave->set_vcc_raw(0xa5a55a5a5a5aa5a5ULL);
        ASSERT_TRUE(cu->execute_instruction(inst.value().get(), *wave).succeeded());
        EXPECT_EQ(wave->vcc_mask(), expected & util::mask<uint64_t>(width));
      };
      check({0x7d0a02fa, 0xff0c0000}, 0xddddddddeeeeeeeeULL); // i32, quad_perm:[0,0,0,0]
      check({0x7d1a0afa, 0xff0c1b03}, 0xbbbbbbbb77777777ULL); // i16, quad_perm:[3,2,1,0]
      // A row shift and a DPP8 marker are outside the qualified forms.
      EXPECT_TRUE(decoder->decode_window(std::array{0x7d0a02fau, 0xff0d0100u}).failed());
      EXPECT_TRUE(decoder->decode_window(std::array{0x7d0a02e9u, 0xff0c0000u}).failed());
    }
  }
}

TEST(DppPermuteTest, Rdna1VopcDppRejectsUnsupported) {
  unsupported_rdna_vopc_dpp_rejects<Rdna1DppTraits>();
}

TEST(DppPermuteTest, Rdna2VopcDppRejectsUnsupported) {
  unsupported_rdna_vopc_dpp_rejects<Rdna2DppTraits>();
}

TEST(SdwaTest, RdnaWave32ExplicitCompareDoesNotClobberAdjacentSgpr) {
  wave32_sdwa_explicit_compare_writes_only_destination_low<Rdna1DppTraits>();
  wave32_sdwa_explicit_compare_writes_only_destination_low<Rdna2DppTraits>();
}

// ---------------------------------------------------------------------------
// SDWA tests
// ---------------------------------------------------------------------------

// These helper tests pin byte placement independently of instruction decode.
// End-to-end callback tests can then distinguish a selector/merge bug here
// from a generated wrapper passing the wrong read or write mask.
TEST(SdwaTest, SrcSelect) {
  using namespace amdgpu::sdwa;
  uint32_t val = 0xDEADBEEF;

  EXPECT_EQ(sdwa_src_select(val, BYTE_0, false), 0xEFu);
  EXPECT_EQ(sdwa_src_select(val, BYTE_1, false), 0xBEu);
  EXPECT_EQ(sdwa_src_select(val, BYTE_2, false), 0xADu);
  EXPECT_EQ(sdwa_src_select(val, BYTE_3, false), 0xDEu);
  EXPECT_EQ(sdwa_src_select(val, WORD_0, false), 0xBEEFu);
  EXPECT_EQ(sdwa_src_select(val, WORD_1, false), 0xDEADu);
  EXPECT_EQ(sdwa_src_select(val, DWORD, false), val);

  // Sign extension.
  EXPECT_EQ(sdwa_src_select(0x00000080, BYTE_0, true), 0xFFFFFF80u);
  EXPECT_EQ(sdwa_src_select(0x00000080, BYTE_0, false), 0x80u);
  EXPECT_EQ(sdwa_src_select(0x00008000, WORD_0, true), 0xFFFF8000u);
}

TEST(SdwaTest, DstMerge) {
  using namespace amdgpu::sdwa;
  // Write result byte 0x42 into BYTE_1, zero-pad rest.
  uint32_t merged = sdwa_dst_merge(0x42, 0xAAAAAAAA, BYTE_1, UNUSED_PAD);
  EXPECT_EQ(merged, 0x00004200u);

  // Preserve unused bytes.
  merged = sdwa_dst_merge(0x42, 0xAABBCCDD, BYTE_1, UNUSED_PRESERVE);
  EXPECT_EQ(merged, 0xAABB42DDu);

  // Full dword: just return result.
  merged = sdwa_dst_merge(0x12345678, 0xAAAAAAAA, DWORD, UNUSED_PAD);
  EXPECT_EQ(merged, 0x12345678u);

  // Sign-extension fills bytes above the selected byte/word and zeroes bytes
  // below it.
  merged = sdwa_dst_merge(0x80, 0xAABBCCDD, BYTE_1, UNUSED_SEXT);
  EXPECT_EQ(merged, 0xFFFF8000u);
  merged = sdwa_dst_merge(0x7F, 0xAABBCCDD, BYTE_3, UNUSED_SEXT);
  EXPECT_EQ(merged, 0x7F000000u);

  // Word destinations exercise both preservation and sign-extension.
  merged = sdwa_dst_merge(0x12345678, 0xAABBCCDD, WORD_0, UNUSED_PRESERVE);
  EXPECT_EQ(merged, 0xAABB5678u);
  merged = sdwa_dst_merge(0x00008000, 0xAABBCCDD, WORD_1, UNUSED_SEXT);
  EXPECT_EQ(merged, 0x80000000u);

  // The source selector and preserve destination mask use the same byte
  // windows; pad/sext destinations are full-dword writes.
  EXPECT_EQ(sdwa_src_byte_mask(BYTE_0), 0b0001);
  EXPECT_EQ(sdwa_src_byte_mask(BYTE_3), 0b1000);
  EXPECT_EQ(sdwa_src_byte_mask(WORD_0), 0b0011);
  EXPECT_EQ(sdwa_src_byte_mask(WORD_1), 0b1100);
  EXPECT_EQ(sdwa_src_byte_mask(DWORD), 0b1111);
  EXPECT_EQ(sdwa_dst_byte_mask(BYTE_1, UNUSED_PRESERVE), 0b0010);
  EXPECT_EQ(sdwa_dst_byte_mask(WORD_1, UNUSED_PRESERVE), 0b1100);
  EXPECT_EQ(sdwa_dst_byte_mask(BYTE_1, UNUSED_PAD), 0b1111);
  EXPECT_EQ(sdwa_dst_byte_mask(BYTE_1, UNUSED_SEXT), 0b1111);
}

// ---------------------------------------------------------------------------
// Scratch address calculation tests
// ---------------------------------------------------------------------------

TEST(ScratchAddrCalcTest, FlatScratchUsesWavefrontBase) {
  // Verify that FLAT with seg==1 (SCRATCH) computes:
  //   address = scratch_base + VGPR[lane] + offset
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 104;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("scratch_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 104, 16);
  ASSERT_NE(wf, nullptr);

  // Set scratch base via the wavefront's dedicated FLAT_SCRATCH register.
  // On CDNA4 this is an architected HW register, not SGPRs s[102:103].
  constexpr uint64_t SCRATCH_BASE = 0x1'0000'0000ULL;
  wf->set_scratch_base(SCRATCH_BASE);

  // Write the same per-lane private byte offset into VGPR[0] for lanes 0 and 1.
  uint32_t vbase = wf->vgpr_alloc().base;
  cu->write_vgpr(vbase, 0, 0x100); // lane 0: offset 0x100
  cu->write_vgpr(vbase, 1, 0x100); // lane 1: offset 0x100

  // Set EXEC so lanes 0 and 1 are active.
  wf->set_exec(0x3ULL);

  // Build a FlatScratchMachineInst with seg=1 (SCRATCH), sve=1 (VADDR enabled),
  // saddr=0x7F (no SADDR), offset=0x10.
  cdna4::FlatScratchMachineInst inst{};
  inst.seg = 1;       // SCRATCH
  inst.sve = 1;       // VADDR enabled
  inst.saddr = 0x7F;  // No SADDR
  inst.addr = 0;      // VGPR index 0
  inst.offset = 0x10; // 13-bit signed offset

  amdgpu::VectorMemState d(amdgpu::GLOBAL_MEM);
  amdgpu::addr_calc::flat_calculate_addresses(inst, *wf, d);

  EXPECT_EQ(d.lane_mask, 0x3ULL);
  // Scratch is stored in the hardware dword-interleaved ("swizzled") layout that
  // rocm-dbgapi reads (rocdbgapi memory.cpp private_swizzled):
  //   addr = scratch_base + (off/4)*lane_count*4 + lane*4 + off%4
  // with off = VGPR + offset = 0x100 + 0x10 = 0x110 and lane_count = 64:
  //   (0x110/4)*64*4 = 0x44 * 256 = 0x4400; lane 0 -> +0, lane 1 -> +4.
  constexpr uint64_t kSwizzledBase = SCRATCH_BASE + 0x4400;
  EXPECT_EQ(d.per_lane_addr[0], kSwizzledBase + 0);
  EXPECT_EQ(d.per_lane_addr[1], kSwizzledBase + 4);
  EXPECT_TRUE(d.scratch_swizzle);
  EXPECT_TRUE(d.requires_scratch_backing);
  EXPECT_EQ(d.scratch_addr_stride, 64u * sizeof(uint32_t));
}

TEST(ScratchAddrCalcTest, FlatScratchSignExtendsScalarStackOffset) {
  amdgpu::GpuMemory mem("signed_scratch_mem");
  amdgpu::L2Cache l2("signed_scratch_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 104;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("signed_scratch_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 104, 16);
  ASSERT_NE(wf, nullptr);
  constexpr uint64_t kScratchBase = 0x1'0000'0000ULL;
  wf->set_scratch_base(kScratchBase);
  wf->set_exec(1);

  const uint32_t vbase = wf->vgpr_alloc().base;
  const uint32_t sbase = wf->sgpr_alloc().base;
  cu->write_vgpr(vbase, 0, 0x40);
  cu->write_sgpr(sbase + 32, static_cast<uint32_t>(-0x20));

  cdna4::FlatScratchMachineInst inst{};
  inst.seg = 1;
  inst.sve = 1;
  inst.saddr = 32;
  inst.addr = 0;
  inst.offset = 0;

  amdgpu::VectorMemState d(amdgpu::GLOBAL_MEM);
  amdgpu::addr_calc::flat_calculate_addresses(inst, *wf, d);

  // Private offset is 0x40 + (-0x20) = 0x20. In the wave64 dword-swizzled
  // layout lane 0 therefore starts 8 rows (8 * 64 * 4 bytes) above the base.
  EXPECT_EQ(d.per_lane_addr[0], kScratchBase + 0x800);
}

TEST(ScratchAddrCalcTest, FlatGlobalDoesNotUseScratchBase) {
  // Verify that FLAT with seg==2 (GLOBAL) does NOT add scratch_base.
  amdgpu::GpuMemory mem("test_mem");
  amdgpu::L2Cache l2("test_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 104;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("global_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 104, 16);
  ASSERT_NE(wf, nullptr);

  // Set scratch base — should be ignored for GLOBAL.
  wf->set_scratch_base(0xDEAD'0000ULL);

  // Write a 64-bit address into VGPR[0:1] lane 0.
  uint32_t vbase = wf->vgpr_alloc().base;
  cu->write_vgpr(vbase, 0, 0x2000);     // low 32
  cu->write_vgpr(vbase + 1, 0, 0x0001); // high 32 → addr = 0x1_0000_2000
  wf->set_exec(1ULL);

  cdna4::FlatMachineInst inst{};
  inst.seg = 2;      // GLOBAL
  inst.saddr = 0x7F; // No SADDR → use 64-bit VGPR pair
  inst.addr = 0;
  inst.offset = 0;
  inst.pad_12 = 0;

  amdgpu::VectorMemState d(amdgpu::GLOBAL_MEM);
  amdgpu::addr_calc::flat_calculate_addresses(inst, *wf, d);

  EXPECT_EQ(d.per_lane_addr[0], 0x1'0000'2000ULL); // No scratch_base added.
}

TEST(RdnaAddrCalcTest, Rdna3Saddr7cUsesVgprPair) {
  amdgpu::GpuMemory mem("rdna3_addr_mem");
  amdgpu::L2Cache l2("rdna3_addr_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna3;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("rdna3_addr_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1ULL);

  uint32_t vbase = wf->vgpr_alloc().base;
  cu->write_vgpr(vbase, 0, 0x2000);
  cu->write_vgpr(vbase + 1, 0, 0x0001);
  cu->write_sgpr(wf->sgpr_alloc().base + 0x7C, 0xDEAD0000);
  cu->write_sgpr(wf->sgpr_alloc().base + 0x7D, 0xDEAD0001);

  rdna3::FlatMachineInst inst{};
  inst.saddr = 0x7C;
  inst.addr = 0;
  inst.offset = 0x20;

  amdgpu::VectorMemState d(amdgpu::GLOBAL_MEM);
  rdna3::flat_calculate_addresses(inst, *wf, d);
  EXPECT_EQ(d.per_lane_addr[0], 0x1'0000'2020ULL);

  cu->write_sgpr(wf->sgpr_alloc().base + 4, 0x3000);
  cu->write_sgpr(wf->sgpr_alloc().base + 5, 0x0002);
  cu->write_vgpr(vbase, 0, 0x40);
  cu->write_vgpr(vbase + 1, 0, 0xDEAD);

  inst.saddr = 4;
  inst.offset = 0x10;
  rdna3::flat_calculate_addresses(inst, *wf, d);
  EXPECT_EQ(d.per_lane_addr[0], 0x2'0000'3050ULL);
}

TEST(RdnaAddrCalcTest, Rdna3ScratchOffUsesDwordInterleavedLaneAddresses) {
  amdgpu::GpuMemory mem("rdna3_scratch_addr_mem");
  amdgpu::L2Cache l2("rdna3_scratch_addr_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna3;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("rdna3_scratch_addr_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x3ULL);
  wf->set_scratch_base(0x6'0000'0000ULL);
  wf->set_scratch_lane_size(0x100);

  uint32_t sbase = wf->sgpr_alloc().base;
  uint32_t vbase = wf->vgpr_alloc().base;
  cu->write_vgpr(vbase, 0, 0x20);
  cu->write_vgpr(vbase, 1, 0x30);
  cu->write_vgpr(vbase + 1, 0, 0xBAD0);
  cu->write_vgpr(vbase + 1, 1, 0xBAD1);
  cu->write_sgpr(sbase + 0x7C, 0xDEAD0000);
  cu->write_sgpr(sbase + 0x7D, 0xDEAD0001);

  rdna3::FlatMachineInst inst{};
  inst.seg = 1;
  inst.saddr = 0x7C;
  inst.sve = 1;
  inst.addr = 0;
  inst.offset = 0x10;

  amdgpu::VectorMemState d(amdgpu::GLOBAL_MEM);
  rdna3::flat_calculate_addresses(inst, *wf, d);
  EXPECT_EQ(d.per_lane_addr[0], 0x6'0000'0600ULL);
  EXPECT_EQ(d.per_lane_addr[1], 0x6'0000'0804ULL);

  cu->write_sgpr(sbase + 4, 0x70);
  cu->write_vgpr(vbase, 0, 0x200);
  cu->write_vgpr(vbase, 1, 0x300);
  inst.saddr = 4;
  inst.sve = 0;
  rdna3::flat_calculate_addresses(inst, *wf, d);
  EXPECT_EQ(d.per_lane_addr[0], 0x6'0000'1000ULL);
  EXPECT_EQ(d.per_lane_addr[1], 0x6'0000'1004ULL);
}

TEST(RdnaScratchExecutionTest, Rdna3B128StoreFeedsB32LoadsWithVectorOffsets) {
  amdgpu::GpuMemory mem("rdna3_scratch_exec_mem");
  amdgpu::L2Cache l2("rdna3_scratch_exec_l2");
  l2.set_backing_memory(&mem);

  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna3;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;
  auto cu = std::make_unique<Rdna3MemoryTestCu>("rdna3_scratch_exec_cu", cfg, &mem, &l2);

  auto *wf = cu->dispatch_wf(0, 0, 128, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x1FULL);
  wf->set_scratch_base(0x6'0000'0000ULL);
  wf->set_scratch_lane_size(0x100);

  const uint32_t vbase = wf->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < 5; ++lane) {
    cu->write_vgpr(vbase + 10, lane, 0x1000u + lane);
    cu->write_vgpr(vbase + 11, lane, 0x1100u + lane);
    cu->write_vgpr(vbase + 12, lane, 0x1200u + lane);
    cu->write_vgpr(vbase + 13, lane, 0x1300u + lane);
    cu->write_vgpr(vbase + 2, lane, lane * 4);
  }

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna3);
  ASSERT_NE(decoder, nullptr);
  auto execute_mem = [&](std::array<uint32_t, 2> words) {
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    cu->execute_and_route(inst.release(), *wf);
  };

  // scratch_store_b128 off, v[10:13], off
  execute_mem({0xDC750000u, 0x007C0A00u});
  // scratch_load_b32 v1, v2, off
  execute_mem({0xDC510000u, 0x01FC0002u});

  EXPECT_EQ(cu->read_vgpr(vbase + 1, 0), 0x1000u);
  EXPECT_EQ(cu->read_vgpr(vbase + 1, 1), 0x1101u);
  EXPECT_EQ(cu->read_vgpr(vbase + 1, 2), 0x1202u);
  EXPECT_EQ(cu->read_vgpr(vbase + 1, 3), 0x1303u);
  EXPECT_EQ(cu->read_vgpr(vbase + 1, 4), 0u);
}

// SMEM SBASE, SOFFSET (SOE=1) and OFFSET[6:0] (IMM=0) name FLAT_SCRATCH / VCC / M0 through the
// scalar-source selector space, never the raw SGPR slice; byte components drop their two LSBs;
// s_scratch_* scales the register offset by 64.
TEST(CdnaAddrCalcTest, SmemOffsetSelectorsAlignmentAndScratchScale) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    amdgpu::GpuMemory mem("cdna_smem_addr_mem");
    amdgpu::L2Cache l2("cdna_smem_addr_l2");
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = 128;
    cfg.vgprs_per_wf = 16;
    cfg.lds_size_kb = 64;
    auto cu = amdgpu::ComputeUnitCore::create("cdna_smem_addr_cu", cfg, &mem, &l2);
    ASSERT_NE(cu, nullptr);
    auto *wf = cu->dispatch_wf(0, 0, 128, 16);
    ASSERT_NE(wf, nullptr);

    constexpr uint64_t kBase = 0x10'0001'0000ULL;
    constexpr uint64_t kVcc = 0x20'0000'1234ULL;
    constexpr uint64_t kScratchBase = 0x30'0003'0000ULL;
    const uint32_t sbase = wf->sgpr_alloc().base;
    cu->write_sgpr(sbase, static_cast<uint32_t>(kBase));
    cu->write_sgpr(sbase + 1, static_cast<uint32_t>(kBase >> 32));
    cu->write_sgpr(sbase + 8, 63);
    for (uint32_t sel :
         {cdna3::OPR_SMEM_OFFSET_FLAT_SCRATCH_LO, cdna3::OPR_SMEM_OFFSET_FLAT_SCRATCH_HI,
          cdna3::OPR_SMEM_OFFSET_VCC_LO, cdna3::OPR_SMEM_OFFSET_VCC_HI,
          cdna3::OPR_SMEM_OFFSET_M0}) { // decoys in the aliasing SGPR slots
      cu->write_sgpr(sbase + sel, 0x777);
    }
    wf->set_m0(0x40);
    wf->set_vcc_raw(kVcc);
    wf->set_scratch_base(kScratchBase);

    amdgpu::SmemMachineInst inst{}; // sbase = s[0:1]
    inst.op = cdna3::kSLoadDwordSmem;
    auto smem_addr = [&] {
      return arch == rocjitsu::IsaFamily::Cdna3 ? cdna3::smem_calculate_address(inst, *wf)
                                                : cdna4::smem_calculate_address(inst, *wf);
    };
    inst.offset = cdna3::OPR_SMEM_OFFSET_M0; // IMM=0
    EXPECT_EQ(smem_addr(), kBase + 0x40) << arch;
    inst.soffset_en = 1;
    inst.offset = 0;
    inst.soffset = cdna3::OPR_SMEM_OFFSET_M0; // SOE=1
    EXPECT_EQ(smem_addr(), kBase + 0x40) << arch;
    inst.soffset = cdna3::OPR_SMEM_OFFSET_VCC_LO;
    EXPECT_EQ(smem_addr(), kBase + 0x1234) << arch;
    inst.soffset = 8; // SOE=1: 63 -> 60
    EXPECT_EQ(smem_addr(), kBase + 60) << arch;
    inst.imm = 1;
    inst.offset = 0x9; // IMM=1 SOE=1: 9 -> 8
    EXPECT_EQ(smem_addr(), kBase + 8 + 60) << arch;
    inst.sbase = cdna3::OPR_SMEM_OFFSET_VCC_LO / 2; // VCC pair, not s[106:107]
    EXPECT_EQ(smem_addr(), kVcc + 8 + 60) << arch;

    inst = {};
    inst.op = cdna3::kSScratchLoadDwordSmem;
    inst.offset = 8; // IMM=0: s8 * 64
    EXPECT_EQ(smem_addr(), kBase + 63 * 64) << arch;
    inst.soffset_en = 1;
    inst.soffset = 8;
    inst.imm = 1;
    inst.offset = 0x10; // IMM=1 SOE=1: 0x10 + s8 * 64
    EXPECT_EQ(smem_addr(), kBase + 0x10 + 63 * 64) << arch;
    inst.sbase = cdna3::OPR_SMEM_OFFSET_FLAT_SCRATCH_LO / 2; // FLAT_SCRATCH pair, not s[102:103]
    EXPECT_EQ(smem_addr(), kScratchBase + 0x10 + 63 * 64) << arch;
  }
}

TEST(RdnaAddrCalcTest, Rdna3SmemSoffsetHandlesNullM0AndSgprSelectors) {
  amdgpu::GpuMemory mem("rdna3_smem_addr_mem");
  amdgpu::L2Cache l2("rdna3_smem_addr_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna3;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("rdna3_smem_addr_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);

  constexpr uint64_t kBase = 0x1'0000'1000ULL;
  uint32_t sbase = wf->sgpr_alloc().base;
  cu->write_sgpr(sbase, static_cast<uint32_t>(kBase));
  cu->write_sgpr(sbase + 1, static_cast<uint32_t>(kBase >> 32));
  cu->write_sgpr(sbase + rdna3::OPR_SMEM_OFFSET_NULL, 0x100);
  cu->write_sgpr(sbase + rdna3::OPR_SMEM_OFFSET_M0, 0x200);
  cu->write_sgpr(sbase + 8, 0x80);
  wf->set_m0(0x40);

  rdna3::SmemMachineInst inst{};
  inst.sbase = 0;
  inst.offset = 0x20;

  inst.soffset = rdna3::OPR_SMEM_OFFSET_NULL;
  EXPECT_EQ(rdna3::smem_calculate_address(inst, *wf), kBase + 0x20);

  inst.soffset = rdna3::OPR_SMEM_OFFSET_M0;
  EXPECT_EQ(rdna3::smem_calculate_address(inst, *wf), kBase + 0x20 + 0x40);

  inst.soffset = 8;
  EXPECT_EQ(rdna3::smem_calculate_address(inst, *wf), kBase + 0x20 + 0x80);
}

TEST(RdnaAddrCalcTest, Rdna3MubufWrapsOffsetPartBeforeBoundsCheck) {
  amdgpu::GpuMemory mem("rdna3_mubuf_wrap_mem");
  amdgpu::L2Cache l2("rdna3_mubuf_wrap_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna3;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("rdna3_mubuf_wrap_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1ULL);

  constexpr uint64_t kBase = 0x2'0000'1000ULL;
  uint32_t sbase = wf->sgpr_alloc().base;
  uint32_t vbase = wf->vgpr_alloc().base;
  cu->write_sgpr(sbase, static_cast<uint32_t>(kBase));
  cu->write_sgpr(sbase + 1, static_cast<uint32_t>(kBase >> 32));
  cu->write_sgpr(sbase + 2, 0x1000);
  cu->write_sgpr(sbase + 3, kRdnaFormat32);
  cu->write_vgpr(vbase + 4, 0, 0xFFFF'FFF0u);

  rdna3::MubufMachineInst inst{};
  inst.srsrc = 0;
  inst.soffset = 0x80;
  inst.offen = 1;
  inst.idxen = 0;
  inst.vaddr = 4;
  inst.offset = 0x10;

  amdgpu::VectorMemState d(amdgpu::GLOBAL_MEM);
  rdna3::mubuf_calculate_addresses(inst, *wf, d);
  EXPECT_EQ(d.lane_mask, 1ULL);
  EXPECT_EQ(d.per_lane_addr[0], kBase);
}

TEST(RdnaAddrCalcTest, Rdna3IndexedBoundsExcludeSoffset) {
  amdgpu::GpuMemory mem("rdna3_mubuf_soffset_mem");
  amdgpu::L2Cache l2("rdna3_mubuf_soffset_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna3;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("rdna3_mubuf_soffset_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1ULL);

  constexpr uint64_t kBase = 0x2'0000'1000ULL;
  uint32_t sbase = wf->sgpr_alloc().base;
  uint32_t vbase = wf->vgpr_alloc().base;
  cu->write_sgpr(sbase, static_cast<uint32_t>(kBase));
  cu->write_sgpr(sbase + 1, static_cast<uint32_t>(kBase >> 32));
  cu->write_sgpr(sbase + 2, 120);
  cu->write_sgpr(sbase + 3, (1u << 28) | kRdnaFormat32); // Index-only mode.
  cu->write_sgpr(sbase + 8, 64);
  cu->write_vgpr(vbase + 4, 0, 116);

  rdna3::MubufMachineInst inst{};
  inst.srsrc = 0;
  inst.soffset = 8;
  inst.offen = 1;
  inst.idxen = 0;
  inst.vaddr = 4;

  amdgpu::VectorMemState d(amdgpu::GLOBAL_MEM);
  rdna3::mubuf_calculate_addresses(inst, *wf, d);
  EXPECT_EQ(d.lane_mask, 1ULL);
  EXPECT_EQ(d.per_lane_addr[0], kBase + 64 + 116);
}

TEST(RdnaAddrCalcTest, Rdna3MubufCompleteBoundsIncludesSoffsetAndPayload) {
  amdgpu::GpuMemory mem("rdna3_mubuf_complete_bounds_mem");
  amdgpu::L2Cache l2("rdna3_mubuf_complete_bounds_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna3;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 64;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("rdna3_mubuf_complete_bounds_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 64);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x3FULL);

  constexpr uint64_t kBase = 0x2'0000'0FFCull;
  constexpr uint32_t kNumRecords = 28;
  constexpr uint32_t kSoffset = 16;
  uint32_t sbase = wf->sgpr_alloc().base;
  uint32_t vbase = wf->vgpr_alloc().base;
  cu->write_sgpr(sbase + 8, static_cast<uint32_t>(kBase));
  cu->write_sgpr(sbase + 9, static_cast<uint32_t>(kBase >> 32));
  cu->write_sgpr(sbase + 10, kNumRecords);
  cu->write_sgpr(sbase + 11, (3u << 28) | kRdnaFormat32); // OOB_SELECT=COMPLETE.
  cu->write_sgpr(sbase + 31, kSoffset);
  for (uint32_t lane = 0; lane < 6; ++lane) {
    cu->write_vgpr(vbase + 37, lane, 4 * (lane + 1));
  }

  rdna3::MubufMachineInst inst{};
  inst.srsrc = 2;
  inst.soffset = 31;
  inst.offen = 1;
  inst.idxen = 0;
  inst.vaddr = 37;

  amdgpu::VectorMemState d(amdgpu::GLOBAL_MEM);
  d.elem_size = 4;
  d.num_elems = 1;
  rdna3::mubuf_calculate_addresses(inst, *wf, d);

  EXPECT_EQ(d.exec_mask, 0x3FULL);
  EXPECT_EQ(d.lane_mask, 0x3ULL);
  EXPECT_EQ(d.per_lane_addr[0], kBase + kSoffset + 4);
  EXPECT_EQ(d.per_lane_addr[1], kBase + kSoffset + 8);
  for (uint32_t lane = 2; lane < 6; ++lane) {
    EXPECT_EQ(d.per_lane_addr[lane], 0ULL) << lane;
  }

  // SWIZZLE_ENABLE without an index source is linear. VOFFSET + OFFSET
  // wraps in 32 bits before SOFFSET participates in the COMPLETE bound.
  cu->write_sgpr(sbase + 9, static_cast<uint32_t>(kBase >> 32) | (1u << 30));
  wf->set_exec(UINT32_MAX);
  inst.offset = 4;
  for (uint32_t lane = 0; lane < 32; ++lane) {
    cu->write_vgpr(vbase + 37, lane, 4u * (lane % 4) - 4u);
  }
  for (uint32_t count : {1u, 2u}) {
    d.num_elems = count;
    rdna3::mubuf_calculate_addresses(inst, *wf, d);
    EXPECT_EQ(d.lane_mask, 0x77777777u);
    if (count == 1) {
      EXPECT_TRUE(d.element_lane_masks.empty());
    } else {
      ASSERT_EQ(d.element_lane_masks.size(), 2u);
      EXPECT_EQ(d.element_lane_masks[0], 0x77777777u);
      EXPECT_EQ(d.element_lane_masks[1], 0x33333333u);
    }
    for (uint32_t lane = 0; lane < 32; ++lane) {
      const uint32_t offset = 4 * (lane % 4);
      EXPECT_EQ(d.per_lane_addr[lane], offset < 12 ? kBase + kSoffset + offset : 0u);
    }
  }
}

TEST(RdnaAddrCalcTest, Rdna4Saddr7cCoversGlobalFlatAndScratch) {
  amdgpu::GpuMemory mem("rdna4_addr_mem");
  amdgpu::L2Cache l2("rdna4_addr_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("rdna4_addr_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1ULL);

  uint32_t vbase = wf->vgpr_alloc().base;
  cu->write_vgpr(vbase, 0, 0x4000);
  cu->write_vgpr(vbase + 1, 0, 0x0003);
  cu->write_sgpr(wf->sgpr_alloc().base + 0x7C, 0xDEAD0000);
  cu->write_sgpr(wf->sgpr_alloc().base + 0x7D, 0xDEAD0001);

  rdna4::VglobalMachineInst global_inst{};
  global_inst.saddr = 0x7C;
  global_inst.vaddr = 0;
  global_inst.ioffset = 0x20;

  amdgpu::VectorMemState d(amdgpu::GLOBAL_MEM);
  rdna4::flat_calculate_addresses(global_inst, *wf, d);
  EXPECT_EQ(d.per_lane_addr[0], 0x3'0000'4020ULL);

  cu->write_sgpr(wf->sgpr_alloc().base + 4, 0x5000);
  cu->write_sgpr(wf->sgpr_alloc().base + 5, 0x0004);
  cu->write_vgpr(vbase, 0, 0x60);
  cu->write_vgpr(vbase + 1, 0, 0xDEAD);

  global_inst.saddr = 4;
  global_inst.ioffset = 0x10;
  rdna4::flat_calculate_addresses(global_inst, *wf, d);
  EXPECT_EQ(d.per_lane_addr[0], 0x4'0000'5070ULL);

  cu->write_vgpr(vbase, 0, 0x8000);
  cu->write_vgpr(vbase + 1, 0, 0x0005);
  cu->write_sgpr(wf->sgpr_alloc().base + 0x7C, 0xBAD00000);
  cu->write_sgpr(wf->sgpr_alloc().base + 0x7D, 0xBAD00001);

  rdna4::VflatMachineInst flat_inst{};
  flat_inst.saddr = 0x7C;
  flat_inst.vaddr = 0;
  flat_inst.ioffset = 0x30;
  rdna4::flat_calculate_addresses(flat_inst, *wf, d);
  EXPECT_EQ(d.per_lane_addr[0], 0x5'0000'8030ULL);

  wf->set_exec(0x3ULL);
  wf->set_scratch_base(0x6'0000'0000ULL);
  wf->set_scratch_lane_size(0x100);
  cu->write_vgpr(vbase, 0, 0x80);
  cu->write_vgpr(vbase, 1, 0x90);
  cu->write_vgpr(vbase + 1, 0, 0xBAD);
  cu->write_sgpr(wf->sgpr_alloc().base + 0x7C, 0xBAD00000);

  rdna4::VscratchMachineInst scratch_inst{};
  scratch_inst.saddr = 0x7C;
  scratch_inst.sve = 1;
  scratch_inst.vaddr = 0;
  scratch_inst.ioffset = 0x24;
  rdna4::flat_calculate_addresses(scratch_inst, *wf, d);
  EXPECT_EQ(d.per_lane_addr[0], 0x6'0000'0000ULL + 0xa4 * wf->wf_size());
  EXPECT_EQ(d.per_lane_addr[1], 0x6'0000'0000ULL + 0xb4 * wf->wf_size() + 4);

  cu->write_sgpr(wf->sgpr_alloc().base + 4, 0x7000);
  cu->write_vgpr(vbase, 0, 0x60);
  cu->write_vgpr(vbase, 1, 0x70);
  scratch_inst.saddr = 4;
  scratch_inst.ioffset = 0x10;
  rdna4::flat_calculate_addresses(scratch_inst, *wf, d);
  EXPECT_EQ(d.per_lane_addr[0], 0x6'0000'0000ULL + 0x7070 * wf->wf_size());
  EXPECT_EQ(d.per_lane_addr[1], 0x6'0000'0000ULL + 0x7080 * wf->wf_size() + 4);

  scratch_inst.sve = 0;
  rdna4::flat_calculate_addresses(scratch_inst, *wf, d);
  EXPECT_EQ(d.per_lane_addr[0], 0x6'0000'0000ULL + 0x7010 * wf->wf_size());
  EXPECT_EQ(d.per_lane_addr[1], 0x6'0000'0000ULL + 0x7010 * wf->wf_size() + 4);
}

TEST(Gfx1250AddrCalcTest, FlatPrivateScratchDecodesLaneBits) {
  ScopedIsaExecutionBackend execution_backend_scope{&cdna5::execution_backend()};
  amdgpu::GpuMemory mem("gfx1250_flat_private_mem");
  amdgpu::L2Cache l2("gfx1250_flat_private_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("gfx1250_flat_private_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 32);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 32u);
  wf->set_exec(0x7ULL);

  constexpr uint64_t kScratchBase = 0x0002'0000'0000'0000ULL;
  constexpr uint64_t kPrivateBase = 0x1000'0000'0000'0000ULL;
  // { PRIVATE_BASE[63:58], 1'0, 5'0, SCRATCH_BASE[56:7] at 51:2, 2'0 }.
  constexpr uint64_t kFlatScratchBase = 0x1000'1000'0000'0000ULL;
  constexpr uint32_t kPrivateSegmentSize = 0x80;
  wf->set_scratch_base(kScratchBase);
  wf->set_scratch_lane_size(kPrivateSegmentSize);
  wf->set_apertures(0x2000'0000'0000'0000ULL, 0x2000'0000'ffff'ffffULL, kPrivateBase,
                    kPrivateBase + (uint64_t{1} << 57) - 1, /*override_launch=*/true);

  cdna5::Operand flat_scratch_base(
      64, cdna5::OperandType::OPR_SRC,
      static_cast<int>(cdna5::OpSelSrc::OPR_SRC_SRC_FLAT_SCRATCH_BASE_LO));
  ASSERT_EQ(amdgpu::RegisterAccess(*wf).read_scalar64(flat_scratch_base), kFlatScratchBase);

  const uint64_t private_offsets[] = {0x10, 0x14, kPrivateSegmentSize + 0x20};
  uint32_t vbase = wf->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < 3; ++lane) {
    uint64_t private_offset = private_offsets[lane];
    uint64_t flat_private_addr =
        kFlatScratchBase + (static_cast<uint64_t>(lane) << 52) + private_offset;
    cu->write_vgpr(vbase, lane, static_cast<uint32_t>(flat_private_addr));
    cu->write_vgpr(vbase + 1, lane, static_cast<uint32_t>(flat_private_addr >> 32));
  }

  cdna5::VflatMachineInst inst{};
  inst.saddr = cdna5::OPR_SREG_NULL;
  inst.vaddr = 0;
  inst.ioffset = 4;

  amdgpu::VectorMemState d(amdgpu::GLOBAL_MEM);
  cdna5::flat_calculate_addresses(inst, *wf, d);

  for (uint32_t lane = 0; lane < 3; ++lane) {
    uint64_t private_offset = private_offsets[lane] + inst.ioffset;
    uint64_t expected = kScratchBase + (private_offset / sizeof(uint32_t)) * 32 * sizeof(uint32_t) +
                        static_cast<uint64_t>(lane) * sizeof(uint32_t) +
                        private_offset % sizeof(uint32_t);
    EXPECT_EQ(d.per_lane_addr[lane], expected) << "lane " << lane;
  }
  EXPECT_TRUE(d.scratch_swizzle);
  EXPECT_TRUE(d.requires_scratch_backing);
  EXPECT_EQ(d.scratch_lane_mask, 0x7u);
  EXPECT_EQ(d.scratch_addr_stride, 32u * sizeof(uint32_t));
}

namespace {

// A CDNA5 wave with globally addressable scratch at kBackingBase.
class Gfx1250PrivateWave {
public:
  static constexpr uint64_t kBackingBase = 0x7fef'e913'0000ULL;
  static constexpr uint64_t kPrivateBase = 0x1000'0000'0000'0000ULL;

  explicit Gfx1250PrivateWave(uint32_t wave_size, uint64_t scratch_base = kBackingBase)
      : execution_backend(&cdna5::execution_backend()) {
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = rocjitsu::IsaFamily::Cdna5;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = 128;
    cfg.vgprs_per_wf = 32;
    cfg.lds_size_kb = 64;
    cu = amdgpu::ComputeUnitCore::create("gfx1250_private_wave_cu", cfg, &mem, &l2);
    if (cu) {
      wf = cu->dispatch_wf(0, 0, 128, 32, wave_size);
    }
    if (wf) {
      wf->set_scratch_base(scratch_base);
      wf->set_scratch_lane_size(0x100);
      wf->set_apertures(0, 0, kPrivateBase, kPrivateBase + (uint64_t{1} << 57) - 1,
                        /*override_launch=*/true);
    }
  }

  uint64_t read_flat_scratch_base(cdna5::OpSelSrc selector, int width = 64) const {
    cdna5::Operand operand(width, cdna5::OperandType::OPR_SRC, static_cast<int>(selector));
    return width == 64 ? amdgpu::RegisterAccess(*wf).read_scalar64(operand)
                       : amdgpu::RegisterAccess(*wf).read_scalar(operand);
  }

  ScopedIsaExecutionBackend execution_backend;
  amdgpu::GpuMemory mem{"gfx1250_private_wave_mem"};
  amdgpu::L2Cache l2{"gfx1250_private_wave_l2"};
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  amdgpu::Wavefront *wf = nullptr;
};

} // namespace

// SRC_FLAT_SCRATCH_BASE as the ISA documents it.
TEST(Gfx1250AddrCalcTest, FlatScratchBaseOperandEncodesTheScratchBase) {
  Gfx1250PrivateWave wave(32);
  ASSERT_NE(wave.wf, nullptr);
  ASSERT_EQ(wave.wf->wf_size(), 32u);
  // { PRIVATE_BASE[63:58], 1'0, 5'0, SCRATCH_BASE[56:7] at 51:2, 2'0 }
  constexpr uint64_t kExpected = 0x1000'03ff'7f48'9800ULL;
  using Selector = cdna5::OpSelSrc;
  EXPECT_EQ(wave.read_flat_scratch_base(Selector::OPR_SRC_SRC_FLAT_SCRATCH_BASE_LO), kExpected);
  // Either selector supplies the whole base to a 64-bit source.
  EXPECT_EQ(wave.read_flat_scratch_base(Selector::OPR_SRC_SRC_FLAT_SCRATCH_BASE_HI), kExpected);
  EXPECT_EQ(wave.read_flat_scratch_base(Selector::OPR_SRC_SRC_FLAT_SCRATCH_BASE_LO, 32),
            static_cast<uint32_t>(kExpected));
  // The ISA leaves a 32-bit HI read undefined; rocjitsu returns the high word.
  EXPECT_EQ(wave.read_flat_scratch_base(Selector::OPR_SRC_SRC_FLAT_SCRATCH_BASE_HI, 32),
            kExpected >> 32);
  EXPECT_EQ(amdgpu::flat_scratch_base_operand(*wave.wf), kExpected);

  // The CDNA5 ISA tops out at wave32, so wave64's layout is only checked on the
  // encoder: { PRIVATE_BASE[63:58], 1'1, 6'0, SCRATCH_BASE[56:8] at 50:2, 2'0 }.
  EXPECT_EQ(amdgpu::encode_flat_scratch_base(Gfx1250PrivateWave::kPrivateBase,
                                             Gfx1250PrivateWave::kBackingBase, 64),
            0x1200'01ff'bfa4'4c00ULL);

  // SCRATCH_BASE[6:0] (wave32) and [7:0] (wave64) are not part of the operand.
  constexpr uint64_t kLowBits = 0x7f;
  Gfx1250PrivateWave unaligned_wave(32, Gfx1250PrivateWave::kBackingBase | kLowBits);
  ASSERT_NE(unaligned_wave.wf, nullptr);
  EXPECT_EQ(unaligned_wave.read_flat_scratch_base(Selector::OPR_SRC_SRC_FLAT_SCRATCH_BASE_LO),
            kExpected);
  EXPECT_EQ(amdgpu::encode_flat_scratch_base(Gfx1250PrivateWave::kPrivateBase,
                                             Gfx1250PrivateWave::kBackingBase | 0xff, 64),
            0x1200'01ff'bfa4'4c00ULL);

  // SCRATCH_BASE[56] is the top bit of the field, at bit 51 (wave32) or 50 (wave64).
  // SCRATCH_BASE[57] is discarded rather than reaching the lane number at bit 52 or 51.
  constexpr uint64_t kTopBits = uint64_t{3} << 56;
  Gfx1250PrivateWave top_wave(32, kTopBits);
  ASSERT_NE(top_wave.wf, nullptr);
  EXPECT_EQ(top_wave.read_flat_scratch_base(Selector::OPR_SRC_SRC_FLAT_SCRATCH_BASE_LO),
            Gfx1250PrivateWave::kPrivateBase | uint64_t{1} << 51);
  EXPECT_EQ(amdgpu::encode_flat_scratch_base(Gfx1250PrivateWave::kPrivateBase, kTopBits, 64),
            Gfx1250PrivateWave::kPrivateBase | uint64_t{1} << 57 | uint64_t{1} << 50);
}

// The generic pointer for (lane, private offset) that rocm-dbgapi builds
// (generic_address_for_address_space + global_swizzled convert_from_global) is
// what LLVM computes as (lane << 52) + src_flat_scratch_base + offset, and the
// translation maps it back to the dword-interleaved backing address.
TEST(Gfx1250AddrCalcTest, EncodedPrivatePointersRoundTripToTheInterleavedBacking) {
  constexpr uint64_t kAlignedBase = Gfx1250PrivateWave::kBackingBase;
  constexpr uint64_t kHighHalfBase = 0xff00'0000'0080'0000ULL;
  constexpr uint64_t kWaveSize = 32;
  // The second backing has the low SCRATCH_BASE bits that SRC_FLAT_SCRATCH_BASE drops set, so
  // its pointers map to the first's aligned backing. The third lies in the high half of the
  // 57-bit VA, which the translation returns in canonical form.
  for (const uint64_t backing : {kAlignedBase, kAlignedBase | 0x7f, kHighHalfBase}) {
    SCOPED_TRACE(backing);
    const uint64_t aligned_base = backing & ~uint64_t{0x7f};
    Gfx1250PrivateWave wave(kWaveSize, backing);
    ASSERT_NE(wave.wf, nullptr);
    const uint64_t base =
        wave.read_flat_scratch_base(cdna5::OpSelSrc::OPR_SRC_SRC_FLAT_SCRATCH_BASE_LO);
    const auto translate = [&](uint64_t pointer) {
      return amdgpu::translate_flat_address(*wave.wf, pointer, 0,
                                            amdgpu::FlatPrivateLayout::EncodedLane);
    };
    for (const uint64_t lane : {0u, 1u, 11u, 31u}) {
      for (const uint64_t offset : {0u, 1u, 4u, 0x24u, 0xfcu, 0x1'0000u, 0xffff'fffcu}) {
        SCOPED_TRACE(testing::Message() << "lane " << lane << " offset " << offset);
        const uint64_t pointer = (lane << 52) + base + offset;
        // rocm-dbgapi: the lane's byte in the scratch memory, with the lane id moved
        // from global bits [6:2] up to [56:52], added to the private aperture base.
        const auto global_address = [&](uint64_t scratch) {
          return scratch + (offset / 4) * (kWaveSize * 4) + lane * 4 + offset % 4;
        };
        const uint64_t aligned_global = global_address(aligned_base);
        const uint64_t swizzled = (lane << 52) |
                                  (((aligned_global >> 7) & ((uint64_t{1} << 50) - 1)) << 2) |
                                  (aligned_global & 3);
        EXPECT_EQ(pointer, Gfx1250PrivateWave::kPrivateBase + swizzled);

        const auto translated = translate(pointer);
        EXPECT_TRUE(translated.private_address);
        EXPECT_TRUE(translated.swizzled);
        EXPECT_EQ(translated.value, aligned_global);
      }
    }
    // The aperture tag selects scratch and the backing comes from the pointer bits, so addresses
    // outside this wave's own scratch decode too: below it and 4 GiB beyond it.
    EXPECT_EQ(translate(base - 4).value, aligned_base - kWaveSize * 4);
    EXPECT_EQ(translate(base + (uint64_t{1} << 32)).value, aligned_base + (uint64_t{1} << 37));
    // Other apertures, and the wave64 space that no CDNA5 wave uses, stay ordinary addresses.
    const uint64_t not_private[] = {
        backing,                    // the raw backing address
        base ^ (uint64_t{1} << 58), // another aperture tag
        base ^ (uint64_t{1} << 57), // the wave64 space
        0x400000,                   // a plain global address
    };
    for (const uint64_t pointer : not_private) {
      SCOPED_TRACE(pointer);
      const auto translated = translate(pointer);
      EXPECT_FALSE(translated.private_address);
      EXPECT_EQ(translated.value, pointer);
    }
  }
}

// With no private aperture programmed the encoded tag is 0, which a pointer built from the
// scratch base and a lane number would otherwise match. Such a wave has no private addresses.
TEST(Gfx1250AddrCalcTest, UnprogrammedPrivateApertureNeverMatchesEncodedPointers) {
  Gfx1250PrivateWave wave(32);
  ASSERT_NE(wave.wf, nullptr);
  wave.wf->set_apertures(0, 0, 0, 0, /*override_launch=*/true);
  wave.wf->set_exec(1);
  ASSERT_NE(wave.wf->scratch_base(), 0u);
  ASSERT_NE(wave.wf->scratch_lane_size(), 0u);

  constexpr uint64_t kLane = 1;
  constexpr uint32_t kOffset = 0x10;
  const uint64_t pointer =
      amdgpu::encode_flat_scratch_base(0, wave.wf->scratch_base(), wave.wf->wf_size()) +
      (kLane << 52) + kOffset;
  const auto translated =
      amdgpu::translate_flat_address(*wave.wf, pointer, 0, amdgpu::FlatPrivateLayout::EncodedLane);
  EXPECT_FALSE(translated.private_address);
  EXPECT_EQ(translated.value, pointer);

  const uint32_t vbase = wave.wf->vgpr_alloc().base;
  wave.cu->write_vgpr(vbase, 0, static_cast<uint32_t>(pointer));
  wave.cu->write_vgpr(vbase + 1, 0, static_cast<uint32_t>(pointer >> 32));
  cdna5::VflatMachineInst inst{};
  inst.saddr = cdna5::OPR_SREG_NULL;
  inst.vaddr = 0;
  amdgpu::VectorMemState d(amdgpu::GLOBAL_MEM);
  cdna5::flat_calculate_addresses(inst, *wave.wf, d);
  EXPECT_EQ(d.per_lane_addr[0], pointer);
  EXPECT_FALSE(d.scratch_swizzle);
  EXPECT_FALSE(d.requires_scratch_backing);
}

// A CDNA5 CU starts from the GC 12.1 windows, which a standalone queue relies on, and explicit
// programming still replaces them, including disabled apertures.
TEST(Gfx1250AddrCalcTest, CuStartsFromTheGc121AperturesUntilProgrammed) {
  ScopedIsaExecutionBackend execution_backend(&cdna5::execution_backend());
  amdgpu::GpuMemory mem("gfx1250_default_apertures_mem");
  amdgpu::L2Cache l2("gfx1250_default_apertures_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 2;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 32;
  auto cu = amdgpu::ComputeUnitCore::create("gfx1250_default_apertures_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);
  const auto *wave = cu->dispatch_wf(0, 0, 128, 32);
  ASSERT_NE(wave, nullptr);
  EXPECT_EQ(wave->shared_aperture_base(), amdgpu::kGc121ShaderApertures.shared_base);
  EXPECT_EQ(wave->shared_aperture_limit(), amdgpu::kGc121ShaderApertures.shared_limit);
  EXPECT_EQ(wave->private_aperture_base(), amdgpu::kGc121ShaderApertures.private_base);
  EXPECT_EQ(wave->private_aperture_limit(), amdgpu::kGc121ShaderApertures.private_limit);
  cu->set_apertures(0, 0, 0, 0);
  const auto *disabled = cu->dispatch_wf(0, 0, 128, 32);
  ASSERT_NE(disabled, nullptr);
  EXPECT_EQ(disabled->shared_aperture_base(), 0u);
  EXPECT_EQ(disabled->private_aperture_base(), 0u);
}

// Only the CDNA5 SRC_FLAT_SCRATCH_BASE operand is encoded. The architected
// SCRATCH_BASE, which the CWSR slot saves and rocm-dbgapi reads back as the raw
// scratch address, and the operand on every other target keep the backing address.
TEST(Gfx1250AddrCalcTest, ScratchBaseStaysRawWhereItIsArchitected) {
  Gfx1250PrivateWave cdna5_wave(32);
  ASSERT_NE(cdna5_wave.wf, nullptr);
  EXPECT_EQ(cdna5_wave.wf->scratch_base(), Gfx1250PrivateWave::kBackingBase);
  EXPECT_NE(amdgpu::flat_scratch_base_operand(*cdna5_wave.wf), Gfx1250PrivateWave::kBackingBase);

  ScopedIsaExecutionBackend execution_backend_scope{&rdna4::execution_backend()};
  amdgpu::GpuMemory mem("gfx12_flat_scratch_base_mem");
  amdgpu::L2Cache l2("gfx12_flat_scratch_base_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("gfx12_flat_scratch_base_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);
  auto *wf = cu->dispatch_wf(0, 0, 128, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_scratch_base(Gfx1250PrivateWave::kBackingBase);
  wf->set_apertures(0, 0, Gfx1250PrivateWave::kPrivateBase,
                    Gfx1250PrivateWave::kPrivateBase + 0xffff'ffffULL, /*override_launch=*/true);
  EXPECT_EQ(amdgpu::flat_scratch_base_operand(*wf), Gfx1250PrivateWave::kBackingBase);
}

TEST(Gfx12AddrCalcTest, ScratchSignedOffsetsAreWidenedBeforeScalingAndAddressing) {
  struct Case {
    const char *name;
    int32_t vector;
    int32_t scalar;
    int32_t immediate;
    bool vector_enabled;
    bool scalar_enabled;
    bool scale;
    uint32_t payload;
  };
  // Every legal combination addresses private byte 32. Negative GPR operands
  // must be sign-extended before addition or payload scaling.
  constexpr Case kCases[] = {
      {"positive control", 16, 16, 0, true, true, false, 4},
      {"negative scalar", 64, -32, 0, true, true, false, 4},
      {"negative vector", -32, 64, 0, true, true, false, 4},
      {"negative immediate", 64, 0, -32, true, false, false, 4},
      {"vector and immediate", -32, 0, 64, true, false, false, 4},
      {"scalar and immediate", 0, -32, 64, false, true, false, 4},
      {"three components", -16, 64, -16, true, true, false, 4},
      {"immediate only", 0, 0, 32, false, false, false, 4},
      {"scaled byte", -4, 36, 0, true, true, true, 1},
      {"scaled halfword", -2, 36, 0, true, true, true, 2},
      {"scaled DWORD", -8, 64, 0, true, true, true, 4},
      {"scaled B64", -4, 64, 0, true, true, true, 8},
      {"scaled B96", -4, 80, 0, true, true, true, 12},
      {"scaled B128", -2, 64, 0, true, true, true, 16},
      {"scaled positive vector", 4, -32, 0, true, true, true, 16},
      {"unscaled SS", 0, -32, 64, false, true, true, 16},
      {"unscaled ST", 0, 0, 32, false, false, true, 16},
  };
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna5, rocjitsu::IsaFamily::Rdna4}) {
    SCOPED_TRACE(arch);
    amdgpu::GpuMemory mem("signed_scratch_mem");
    amdgpu::L2Cache l2("signed_scratch_l2");
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = 128;
    cfg.vgprs_per_wf = 32;
    cfg.lds_size_kb = 64;
    auto cu = amdgpu::ComputeUnitCore::create("signed_scratch_cu", cfg, &mem, &l2);
    ASSERT_NE(cu, nullptr);
    auto *wf = cu->dispatch_wf(0, 0, 128, 32);
    ASSERT_NE(wf, nullptr);
    constexpr uint64_t kScratchBase = 0x10'0000;
    constexpr uint32_t kScratchLaneSize = 256;
    constexpr uint64_t kActiveLanes = 1u | (uint64_t{1} << 31);
    constexpr uint64_t kInactiveAddress = 0xDEAD'BEEF;
    wf->set_scratch_base(kScratchBase);
    wf->set_scratch_lane_size(kScratchLaneSize);
    wf->set_exec(kActiveLanes);
    const uint32_t sbase = wf->sgpr_alloc().base;
    const uint32_t vbase = wf->vgpr_alloc().base;
    for (const Case &test : kCases) {
      if (arch == rocjitsu::IsaFamily::Rdna4 && test.scale) {
        continue;
      }
      SCOPED_TRACE(test.name);
      cu->write_sgpr(sbase + 4, static_cast<uint32_t>(test.scalar));
      cu->write_vgpr(vbase, 0, static_cast<uint32_t>(test.vector));
      cu->write_vgpr(vbase, 31, static_cast<uint32_t>(test.vector));
      amdgpu::VectorMemState state(amdgpu::GLOBAL_MEM);
      state.elem_size = std::min(test.payload, 4u);
      state.num_elems = test.payload / state.elem_size;
      state.per_lane_addr[1] = kInactiveAddress;
      if (arch == rocjitsu::IsaFamily::Cdna5) {
        cdna5::VscratchMachineInst inst{};
        inst.saddr = test.scalar_enabled ? 4 : cdna5::OPR_SREG_NULL;
        inst.sve = test.vector_enabled;
        inst.vaddr = 0;
        inst.ioffset = static_cast<uint32_t>(test.immediate) & 0x00FF'FFFFu;
        inst.scale_offset = test.scale;
        cdna5::flat_calculate_addresses(inst, *wf, state);
        EXPECT_TRUE(state.scratch_swizzle);
        EXPECT_EQ(state.scratch_lane_mask, kActiveLanes);
        EXPECT_EQ(state.scratch_addr_stride, 32u * sizeof(uint32_t));
      } else {
        rdna4::VscratchMachineInst inst{};
        inst.saddr = test.scalar_enabled ? 4 : rdna4::OPR_SREG_NULL;
        inst.sve = test.vector_enabled;
        inst.vaddr = 0;
        inst.ioffset = static_cast<uint32_t>(test.immediate) & 0x00FF'FFFFu;
        rdna4::flat_calculate_addresses(inst, *wf, state);
      }
      EXPECT_EQ(state.lane_mask, kActiveLanes);
      EXPECT_EQ(state.exec_mask, kActiveLanes);
      EXPECT_EQ(state.per_lane_addr[1], kInactiveAddress);
      for (uint32_t lane : {0u, 31u}) {
        const uint64_t expected = kScratchBase + 32 * 32 + lane * sizeof(uint32_t);
        EXPECT_EQ(state.per_lane_addr[lane], expected);
      }
    }
    wf->halt();
  }
}

TEST(Gfx1250AddrCalcTest, ScratchUsesDwordInterleavedWave32Layout) {
  ScopedIsaExecutionBackend execution_backend_scope{&cdna5::execution_backend()};
  amdgpu::GpuMemory mem("gfx1250_scratch_mem");
  amdgpu::L2Cache l2("gfx1250_scratch_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 32;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("gfx1250_scratch_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x3);
  constexpr uint64_t kScratchBase = 0x0002'0000'0000'0000ULL;
  wf->set_scratch_base(kScratchBase);
  wf->set_scratch_lane_size(0x100);

  const uint32_t vbase = wf->vgpr_alloc().base;
  cu->write_vgpr(vbase, 0, 0x20);
  cu->write_vgpr(vbase, 1, 0x30);

  cdna5::VscratchMachineInst inst{};
  inst.saddr = cdna5::OPR_SREG_NULL;
  inst.sve = 1;
  inst.vaddr = 0;
  inst.ioffset = 4;

  amdgpu::VectorMemState d(amdgpu::GLOBAL_MEM);
  cdna5::flat_calculate_addresses(inst, *wf, d);

  // private offsets 0x24 and 0x34 are dword-swizzled across 32 lanes.
  EXPECT_EQ(d.per_lane_addr[0], kScratchBase + 0x480);
  EXPECT_EQ(d.per_lane_addr[1], kScratchBase + 0x684);
  EXPECT_TRUE(d.scratch_swizzle);
  EXPECT_TRUE(d.requires_scratch_backing);
  EXPECT_EQ(d.scratch_lane_mask, 0x3u);
  EXPECT_EQ(d.scratch_addr_stride, 32u * sizeof(uint32_t));
}

TEST(RdnaAddrCalcTest, Rdna4SmemSoffsetHandlesNullM0AndSgprSelectors) {
  amdgpu::GpuMemory mem("rdna4_smem_addr_mem");
  amdgpu::L2Cache l2("rdna4_smem_addr_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("rdna4_smem_addr_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);

  constexpr uint64_t kBase = 0x2'0000'1000ULL;
  uint32_t sbase = wf->sgpr_alloc().base;
  cu->write_sgpr(sbase, static_cast<uint32_t>(kBase));
  cu->write_sgpr(sbase + 1, static_cast<uint32_t>(kBase >> 32));
  cu->write_sgpr(sbase + rdna4::OPR_SMEM_OFFSET_NULL, 0x100);
  cu->write_sgpr(sbase + rdna4::OPR_SMEM_OFFSET_M0, 0x200);
  cu->write_sgpr(sbase + 8, 0x80);
  wf->set_m0(0x40);

  rdna4::SmemMachineInst inst{};
  inst.sbase = 0;
  inst.ioffset = 0x20;

  inst.soffset = rdna4::OPR_SMEM_OFFSET_NULL;
  EXPECT_EQ(rdna4::smem_calculate_address(inst, *wf), kBase + 0x20);

  inst.soffset = rdna4::OPR_SMEM_OFFSET_M0;
  EXPECT_EQ(rdna4::smem_calculate_address(inst, *wf), kBase + 0x20 + 0x40);

  inst.soffset = 8;
  EXPECT_EQ(rdna4::smem_calculate_address(inst, *wf), kBase + 0x20 + 0x80);
}

TEST(RdnaAddrCalcTest, Rdna4VbufferUsesDecodedRsrcAndOptionalSoffset) {
  amdgpu::GpuMemory mem("rdna4_vbuffer_addr_mem");
  amdgpu::L2Cache l2("rdna4_vbuffer_addr_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("rdna4_vbuffer_addr_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x3ULL);

  uint32_t sbase = wf->sgpr_alloc().base;
  uint32_t vbase = wf->vgpr_alloc().base;
  constexpr uint64_t kBase = 0x2'0000'1000ULL;
  cu->write_sgpr(sbase + 4, 0x1000);
  cu->write_sgpr(sbase + 5, 0x0002);
  cu->write_sgpr(sbase + 6, 0xDEAD0006);
  cu->write_sgpr(sbase + 7, (2u << 28) | (20u << 12));

  // A previous implementation incorrectly treated rsrc as a descriptor index and
  // read s[rsrc * 4:rsrc * 4 + 3]. Keep that range distinct so the test fails
  // if the decoded first-SGPR selector is scaled again.
  cu->write_sgpr(sbase + 16, 0xBAD00010);
  cu->write_sgpr(sbase + 17, 0xBAD00011);

  cu->write_vgpr(vbase + 4, 0, 0x20);
  cu->write_vgpr(vbase + 4, 1, 0x30);

  rdna4::VbufferMachineInst inst{};
  inst.rsrc = 4;
  inst.soffset = rdna4::OPR_SREG_M0_NULL;
  inst.offen = 1;
  inst.idxen = 0;
  inst.vaddr = 4;
  inst.ioffset = 0x10;

  amdgpu::VectorMemState d(amdgpu::GLOBAL_MEM);
  d.elem_size = 4;
  d.num_elems = 1;
  rdna4::mubuf_calculate_addresses(inst, *wf, d);
  EXPECT_EQ(d.lane_mask, 0x3ULL);
  EXPECT_EQ(d.per_lane_addr[0], kBase + 0x20 + 0x10);
  EXPECT_EQ(d.per_lane_addr[1], kBase + 0x30 + 0x10);

  cu->write_sgpr(sbase + 8, 0x80);
  inst.soffset = 8;
  rdna4::mubuf_calculate_addresses(inst, *wf, d);
  EXPECT_EQ(d.per_lane_addr[0], kBase + 0x20 + 0x10 + 0x80);

  wf->set_m0(0x40);
  inst.soffset = rdna4::OPR_SREG_M0_M0;
  rdna4::mubuf_calculate_addresses(inst, *wf, d);
  EXPECT_EQ(d.per_lane_addr[0], kBase + 0x20 + 0x10 + 0x40);
}

TEST(RdnaAddrCalcTest, Rdna4VbufferWrapsOffsetPartBeforeBaseAddition) {
  amdgpu::GpuMemory mem("rdna4_vbuffer_wrap_mem");
  amdgpu::L2Cache l2("rdna4_vbuffer_wrap_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("rdna4_vbuffer_wrap_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1ULL);

  constexpr uint64_t kBase = 0x2'0000'1000ULL;
  uint32_t sbase = wf->sgpr_alloc().base;
  uint32_t vbase = wf->vgpr_alloc().base;
  cu->write_sgpr(sbase + 4, static_cast<uint32_t>(kBase));
  cu->write_sgpr(sbase + 5, static_cast<uint32_t>(kBase >> 32));
  cu->write_sgpr(sbase + 6, 0x1000);
  cu->write_sgpr(sbase + 7, (3u << 28) | kRdnaFormat32); // Complete byte-range bounds.
  cu->write_vgpr(vbase + 4, 0, 0xFFFF'8200u);

  rdna4::VbufferMachineInst inst{};
  inst.rsrc = 4;
  inst.soffset = rdna4::OPR_SREG_M0_NULL;
  inst.offen = 1;
  inst.idxen = 0;
  inst.vaddr = 4;
  inst.ioffset = 0x7E00;

  amdgpu::VectorMemState d(amdgpu::GLOBAL_MEM);
  d.elem_size = 4;
  d.num_elems = 1;
  rdna4::mubuf_calculate_addresses(inst, *wf, d);
  EXPECT_EQ(d.lane_mask, 1ULL);
  EXPECT_EQ(d.per_lane_addr[0], kBase);

  // With index-only bounds, the lane is valid even when index * stride + voffset wraps.
  cu->write_sgpr(sbase + 5, static_cast<uint32_t>(kBase >> 32) | (8u << 16));
  cu->write_sgpr(sbase + 7, (1u << 28) | kRdnaFormat32);
  cu->write_vgpr(vbase + 4, 0, 1);
  cu->write_vgpr(vbase + 5, 0, 0xffff'fff8u);
  inst.idxen = 1;
  inst.ioffset = 0;
  rdna4::mubuf_calculate_addresses(inst, *wf, d);
  EXPECT_EQ(d.lane_mask, 1ULL);
  EXPECT_EQ(d.per_lane_addr[0], kBase);
}

TEST(RdnaAddrCalcTest, Rdna4VbufferCompleteBoundsSuppressNullResource) {
  amdgpu::GpuMemory mem("rdna4_vbuffer_null_resource_mem");
  amdgpu::L2Cache l2("rdna4_vbuffer_null_resource_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("rdna4_vbuffer_null_resource_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x3ULL);

  uint32_t sbase = wf->sgpr_alloc().base;
  uint32_t vbase = wf->vgpr_alloc().base;
  cu->write_sgpr(sbase + 4, 0);
  cu->write_sgpr(sbase + 5, 0);
  cu->write_sgpr(sbase + 6, 0);
  cu->write_sgpr(sbase + 7, 0x30020000);
  cu->write_vgpr(vbase + 4, 0, 0);
  cu->write_vgpr(vbase + 4, 1, 0x80);

  rdna4::VbufferMachineInst inst{};
  inst.op = rdna4::kBufferLoadB32Vbuffer;
  inst.rsrc = 4;
  inst.soffset = rdna4::OPR_SREG_M0_NULL;
  inst.offen = 1;
  inst.vaddr = 4;

  amdgpu::VectorMemState d(amdgpu::GLOBAL_MEM);
  d.elem_size = 4;
  d.num_elems = 1;
  rdna4::mubuf_calculate_addresses(inst, *wf, d);

  EXPECT_EQ(d.exec_mask, 0x3ULL);
  EXPECT_EQ(d.lane_mask, 0ULL);
  EXPECT_EQ(d.per_lane_addr[0], 0ULL);
  EXPECT_EQ(d.per_lane_addr[1], 0ULL);
}

std::array<uint32_t, 4> encode_gfx1250_buffer_resource(uint64_t base, uint64_t num_records,
                                                       uint32_t raw_stride = 0,
                                                       uint32_t stride_scale_encoding = 0,
                                                       bool swizzle = false,
                                                       bool oob_select = false, uint32_t type = 0) {
  return {
      static_cast<uint32_t>(base),
      static_cast<uint32_t>((base >> 32) & 0x01FF'FFFFu) |
          static_cast<uint32_t>((num_records & 0x7Fu) << 25),
      static_cast<uint32_t>(num_records >> 7),
      static_cast<uint32_t>((num_records >> 39) & 0x3Fu) | ((raw_stride & 0x3FFFu) << 12) |
          ((stride_scale_encoding & 0x3u) << 26) | (static_cast<uint32_t>(swizzle) << 28) |
          (static_cast<uint32_t>(oob_select) << 29) | ((type & 0x3u) << 30),
  };
}

void write_gfx1250_buffer_resource(amdgpu::ComputeUnitCore &cu, amdgpu::Wavefront &wf,
                                   uint32_t first_sgpr, const std::array<uint32_t, 4> &resource) {
  for (uint32_t i = 0; i < resource.size(); ++i) {
    cu.write_sgpr(wf.sgpr_alloc().base + first_sgpr + i, resource[i]);
  }
}

void expect_element_lane_masks(const amdgpu::ElementLaneMasks &masks,
                               std::initializer_list<uint64_t> expected) {
  const auto actual = masks.view();
  ASSERT_EQ(actual.size(), expected.size());
  EXPECT_TRUE(std::ranges::equal(actual, expected));
}

TEST(AmdgpuElementLaneMasksTest, UsesInlineWidthAndPreservesLargerFallback) {
  amdgpu::ElementLaneMasks masks;
  EXPECT_TRUE(masks.empty());
  EXPECT_EQ(amdgpu::ElementLaneMasks::kInlineCapacity, 4u);

  masks.assign(amdgpu::ElementLaneMasks::kInlineCapacity, 0x3u);
  masks[2] = 0x1u;
  expect_element_lane_masks(masks, {0x3u, 0x3u, 0x1u, 0x3u});

  masks.assign(32, 0x5u);
  EXPECT_EQ(masks.size(), 32u);
  masks[31] = 0x7u;
  const auto overflow_view = masks.view();
  ASSERT_EQ(overflow_view.size(), 32u);
  EXPECT_TRUE(std::ranges::all_of(overflow_view.first(overflow_view.size() - 1),
                                  [](uint64_t mask) { return mask == 0x5u; }));
  EXPECT_EQ(overflow_view.back(), 0x7u);

  masks.assign(amdgpu::ElementLaneMasks::kInlineCapacity, 0x9u);
  expect_element_lane_masks(masks, {0x9u, 0x9u, 0x9u, 0x9u});

  masks.clear();
  EXPECT_TRUE(masks.empty());
}

TEST(Gfx1250AddrCalcTest, DecodesBufferResourceFields) {
  constexpr uint64_t kBase = 0x0101'2345'6789'ABCDULL;
  constexpr uint64_t kNumRecords = 0x0123'4567'89ABULL;
  constexpr uint32_t kRawStride = 0x1234;
  auto words = encode_gfx1250_buffer_resource(kBase, kNumRecords, kRawStride,
                                              /*stride_scale_encoding=*/3, /*swizzle=*/true,
                                              /*oob_select=*/true, /*type=*/2);

  cdna5::BufferResource resource =
      cdna5::decode_buffer_resource(words[0], words[1], words[2], words[3]);
  // Bit 56 of the 57-bit base is set, so the base decodes to its canonical form.
  EXPECT_EQ(resource.base_address, 0xff01'2345'6789'ABCDULL);
  EXPECT_EQ(resource.num_records, kNumRecords);
  EXPECT_EQ(resource.raw_stride, kRawStride);
  EXPECT_EQ(resource.stride_scale_encoding, 3);
  EXPECT_EQ(resource.stride, kRawStride * 32);
  EXPECT_TRUE(resource.swizzle_enabled);
  EXPECT_TRUE(resource.oob_select);
  EXPECT_EQ(resource.type, 2);
}

TEST(Gfx1250AddrCalcTest, NonBufferResourceTypesSuppressAccess) {
  amdgpu::GpuMemory mem("gfx1250_vbuffer_type_mem");
  amdgpu::L2Cache l2("gfx1250_vbuffer_type_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("gfx1250_vbuffer_type_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x3u);

  cdna5::VbufferMachineInst inst{};
  inst.rsrc = 40;
  inst.soffset = cdna5::OPR_SREG_NULL;
  for (uint32_t type = 1; type <= 3; ++type) {
    write_gfx1250_buffer_resource(
        *cu, *wf, 40,
        encode_gfx1250_buffer_resource(/*base=*/0x4000, /*num_records=*/64,
                                       /*raw_stride=*/16, /*stride_scale_encoding=*/0,
                                       /*swizzle=*/false, /*oob_select=*/false, type));
    amdgpu::VectorMemState state(amdgpu::GLOBAL_MEM);
    state.elem_size = 4;
    state.num_elems = 1;
    cdna5::mubuf_calculate_addresses(inst, *wf, state);
    EXPECT_EQ(state.exec_mask, 0u);
    EXPECT_EQ(state.lane_mask, 0u);
    EXPECT_TRUE(state.element_lane_masks.empty());
  }
}

TEST(Gfx1250AddrCalcTest, VbufferUses45BitBufferOffsetAnd57BitBase) {
  amdgpu::GpuMemory mem("gfx1250_vbuffer_wrap_mem");
  amdgpu::L2Cache l2("gfx1250_vbuffer_wrap_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("gfx1250_vbuffer_wrap_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1ULL);

  constexpr uint64_t kBase = 0x0100'0002'0000'1000ULL;
  constexpr uint64_t kOffset = uint64_t{1} << 32;
  uint32_t vbase = wf->vgpr_alloc().base;
  write_gfx1250_buffer_resource(*cu, *wf, 4, encode_gfx1250_buffer_resource(kBase, kOffset + 4));
  cu->write_vgpr(vbase + 4, 0, 0xFFFF'8200u);

  cdna5::VbufferMachineInst inst{};
  inst.rsrc = 4;
  inst.soffset = cdna5::OPR_SREG_NULL;
  inst.offen = 1;
  inst.idxen = 0;
  inst.vaddr = 4;
  inst.ioffset = 0x7E00;

  amdgpu::VectorMemState address_state(amdgpu::GLOBAL_MEM);
  address_state.elem_size = 4;
  address_state.num_elems = 1;
  cdna5::mubuf_calculate_addresses(inst, *wf, address_state);
  EXPECT_EQ(address_state.lane_mask, 1ULL);
  // kBase + kOffset in canonical form, as DRM maps the upper half.
  EXPECT_EQ(address_state.per_lane_addr[0], 0xff00'0003'0000'1000ULL);
  expect_element_lane_masks(address_state.element_lane_masks, {1ULL});
}

TEST(Gfx1250AddrCalcTest, VbufferRangeCheckDoesNotWrapAt45Bits) {
  amdgpu::GpuMemory mem("gfx1250_vbuffer_range_wrap_mem");
  amdgpu::L2Cache l2("gfx1250_vbuffer_range_wrap_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("gfx1250_vbuffer_range_wrap_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x1FULL);

  constexpr uint64_t kBase = 0x2'0000'1000ULL;
  constexpr uint64_t kMaxNumRecords = (uint64_t{1} << 45) - 1;
  constexpr uint32_t kRawStride = 8192;
  write_gfx1250_buffer_resource(*cu, *wf, 40,
                                encode_gfx1250_buffer_resource(kBase, kMaxNumRecords, kRawStride,
                                                               /*stride_scale_encoding=*/1));
  uint32_t vbase = wf->vgpr_alloc().base;
  cu->write_vgpr(vbase + 4, 0, 0);
  cu->write_vgpr(vbase + 5, 0, 0);
  cu->write_vgpr(vbase + 4, 1, uint32_t{1} << 30);
  cu->write_vgpr(vbase + 5, 1, 0);
  cu->write_vgpr(vbase + 4, 2, (uint32_t{1} << 30) - 1);
  cu->write_vgpr(vbase + 5, 2, 32763);
  cu->write_vgpr(vbase + 4, 3, (uint32_t{1} << 30) - 1);
  cu->write_vgpr(vbase + 5, 3, 32764);
  cu->write_vgpr(vbase + 4, 4, uint32_t{1} << 30);
  cu->write_vgpr(vbase + 5, 4, 1);

  cdna5::VbufferMachineInst inst{};
  inst.rsrc = 40;
  inst.soffset = cdna5::OPR_SREG_NULL;
  inst.idxen = 1;
  inst.offen = 1;
  inst.vaddr = 4;

  amdgpu::VectorMemState range_state(amdgpu::GLOBAL_MEM);
  range_state.elem_size = 4;
  range_state.num_elems = 1;
  cdna5::mubuf_calculate_addresses(inst, *wf, range_state);
  EXPECT_EQ(range_state.lane_mask, 0x5ULL);
  expect_element_lane_masks(range_state.element_lane_masks, {0x5ULL});
  EXPECT_EQ(range_state.per_lane_addr[0], kBase);
  EXPECT_EQ(range_state.per_lane_addr[1], 0ULL);
  EXPECT_EQ(range_state.per_lane_addr[2], kBase + kMaxNumRecords - 4);
  EXPECT_EQ(range_state.per_lane_addr[3], 0ULL);
  EXPECT_EQ(range_state.per_lane_addr[4], 0ULL);
}

TEST(Gfx1250AddrCalcTest, LinearDwordStoresKeepTheFullBoundsAndLaneMask) {
  amdgpu::GpuMemory mem("store_bounds_mem");
  amdgpu::L2Cache l2("store_bounds_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("store_bounds_cu", cfg, &mem, &l2);
  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  ASSERT_NE(wf, nullptr);
  cdna5::VbufferMachineInst inst{};
  inst.rsrc = 40;
  inst.soffset = 4;
  inst.ioffset = 1;
  inst.offen = 1;
  inst.vaddr = 4;
  cu->write_sgpr(wf->sgpr_alloc().base + 4, 3);
  wf->set_exec(UINT32_MAX);
  const uint32_t base = wf->vgpr_alloc().base;
  constexpr uint64_t global = 0x1'0000'0000;
  for (uint32_t lane = 0; lane < 32; ++lane) {
    cu->write_vgpr(base + 4, lane, lane % 2 ? 4 * lane : UINT32_MAX);
  }
  for (uint64_t bound : {uint64_t{4}, uint64_t{64}, global + 6, global + 7, global + 32}) {
    SCOPED_TRACE(bound);
    write_gfx1250_buffer_resource(*cu, *wf, 40, encode_gfx1250_buffer_resource(global, bound));
    amdgpu::VectorMemState store(amdgpu::GLOBAL_MEM);
    store.elem_size = 4;
    store.num_elems = 1;
    store.is_load = false;
    cdna5::mubuf_calculate_addresses(inst, *wf, store);
    uint64_t valid_lanes = 0;
    for (uint32_t lane = 0; lane < 32; ++lane) {
      const uint64_t offset = lane % 2 ? 4 * lane : UINT32_MAX;
      const bool valid = 4 + offset + 4 <= bound;
      valid_lanes |= uint64_t{valid} << lane;
      EXPECT_EQ(store.per_lane_addr[lane], valid ? global + 4 + offset : 0);
    }
    EXPECT_EQ(store.lane_mask, valid_lanes);
    expect_element_lane_masks(store.element_lane_masks, {valid_lanes});
  }
}

TEST(Gfx1250AddrCalcTest, VbufferRangeCheckAcceptsExactEndOnly) {
  amdgpu::GpuMemory mem("gfx1250_vbuffer_exact_end_mem");
  amdgpu::L2Cache l2("gfx1250_vbuffer_exact_end_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("gfx1250_vbuffer_exact_end_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x3ULL);

  constexpr uint64_t kBase = 0x2'0000'1800ULL;
  write_gfx1250_buffer_resource(*cu, *wf, 40,
                                encode_gfx1250_buffer_resource(kBase, /*num_records=*/8));
  uint32_t vbase = wf->vgpr_alloc().base;
  cu->write_vgpr(vbase + 4, 0, 4);
  cu->write_vgpr(vbase + 4, 1, 5);

  cdna5::VbufferMachineInst inst{};
  inst.rsrc = 40;
  inst.soffset = cdna5::OPR_SREG_NULL;
  inst.offen = 1;
  inst.vaddr = 4;

  amdgpu::VectorMemState boundary_state(amdgpu::GLOBAL_MEM);
  boundary_state.elem_size = 4;
  boundary_state.num_elems = 1;
  cdna5::mubuf_calculate_addresses(inst, *wf, boundary_state);
  EXPECT_EQ(boundary_state.lane_mask, 0x1ULL);
  expect_element_lane_masks(boundary_state.element_lane_masks, {0x1ULL});
  EXPECT_EQ(boundary_state.per_lane_addr[0], kBase + 4);
  EXPECT_EQ(boundary_state.per_lane_addr[1], 0ULL);

  // Exercise the full-wave linear path with a nonzero bias and alternating
  // exact-end and crossing halfwords, bounded by either STRIDE or NUM_RECORDS.
  wf->set_exec(UINT64_MAX);
  const uint64_t even_lanes = wf->exec() & 0x5555'5555'5555'5555ULL;
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu->write_vgpr(vbase + 4, lane, 3 + (lane & 1));
  }
  cu->write_sgpr(wf->sgpr_alloc().base + 4, 2);
  inst.soffset = 4;
  inst.ioffset = 1;
  for (const bool structured : {false, true}) {
    write_gfx1250_buffer_resource(
        *cu, *wf, 40,
        encode_gfx1250_buffer_resource(kBase, structured ? 64 : 8, 8, 0, false, structured));
    amdgpu::VectorMemState full(amdgpu::GLOBAL_MEM);
    full.elem_size = 2;
    full.num_elems = 1;
    cdna5::mubuf_calculate_addresses(inst, *wf, full);
    EXPECT_EQ(full.lane_mask, even_lanes);
    expect_element_lane_masks(full.element_lane_masks, {even_lanes});
    for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
      EXPECT_EQ(full.per_lane_addr[lane], lane & 1 ? 0 : kBase + 6);
    }
    cu->write_sgpr(wf->sgpr_alloc().base + 4, UINT32_MAX);
    cdna5::mubuf_calculate_addresses(inst, *wf, full);
    EXPECT_EQ(full.lane_mask, 0u);
    expect_element_lane_masks(full.element_lane_masks, {0});
    for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
      EXPECT_EQ(full.per_lane_addr[lane], 0u);
    }
    cu->write_sgpr(wf->sgpr_alloc().base + 4, 2);
  }
}

TEST(Gfx1250AddrCalcTest, VbufferZeroNumRecordsMasksAllLanes) {
  amdgpu::GpuMemory mem("gfx1250_vbuffer_zero_records_mem");
  amdgpu::L2Cache l2("gfx1250_vbuffer_zero_records_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("gfx1250_vbuffer_zero_records_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x3ULL);

  // The rocjitsu runtime represents a null optional pointer with an all-zero
  // descriptor. This is a runtime convention, not a distinguished ISA
  // descriptor encoding. Its zero-sized range makes every access out of bounds.
  uint32_t vbase = wf->vgpr_alloc().base;
  cu->write_vgpr(vbase + 4, 0, 0);
  cu->write_vgpr(vbase + 4, 1, 0x1000);

  cdna5::VbufferMachineInst inst{};
  inst.rsrc = 40;
  inst.soffset = cdna5::OPR_SREG_NULL;
  inst.offen = 1;
  inst.idxen = 0;
  inst.vaddr = 4;

  amdgpu::VectorMemState null_range_state(amdgpu::GLOBAL_MEM);
  null_range_state.elem_size = 4;
  null_range_state.num_elems = 1;
  cdna5::mubuf_calculate_addresses(inst, *wf, null_range_state);
  EXPECT_EQ(null_range_state.exec_mask, 0x3ULL);
  EXPECT_EQ(null_range_state.lane_mask, 0ULL);
  EXPECT_EQ(null_range_state.per_lane_addr[0], 0ULL);
  EXPECT_EQ(null_range_state.per_lane_addr[1], 0ULL);
}

TEST(Gfx1250AddrCalcTest, DescriptorCannotMixAdjacentWaveSgprs) {
  amdgpu::GpuMemory mem("gfx1250_vbuffer_cross_wave_sgpr_mem");
  amdgpu::L2Cache l2("gfx1250_vbuffer_cross_wave_sgpr_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 2;
  cfg.sgprs_per_wf = 106;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("gfx1250_vbuffer_cross_wave_sgpr_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *executing_wave = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  auto *adjacent_wave = cu->dispatch_wf(1, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(executing_wave, nullptr);
  ASSERT_NE(adjacent_wave, nullptr);
  executing_wave->set_exec(1ULL);
  ASSERT_EQ(adjacent_wave->sgpr_alloc().base, executing_wave->sgpr_alloc().base + cfg.sgprs_per_wf);

  constexpr uint64_t kBase = 0x2'0000'1000ULL;
  const uint32_t descriptor = executing_wave->sgpr_alloc().base + cfg.sgprs_per_wf - 2;
  cu->write_sgpr(descriptor, static_cast<uint32_t>(kBase));
  // Keep the base address unchanged while making the in-range descriptor
  // words describe one record. The complete descriptor still must be denied.
  cu->write_sgpr(descriptor + 1, static_cast<uint32_t>(kBase >> 32) | (1u << 25));
  cu->write_sgpr(adjacent_wave->sgpr_alloc().base, 1u);
  cu->write_sgpr(adjacent_wave->sgpr_alloc().base + 1, 0u);

  cdna5::VbufferMachineInst inst{};
  inst.rsrc = cfg.sgprs_per_wf - 2;
  inst.soffset = cdna5::OPR_SREG_NULL;

  amdgpu::VectorMemState d(amdgpu::GLOBAL_MEM);
  d.elem_size = 4;
  d.num_elems = 1;
  cdna5::mubuf_calculate_addresses(inst, *executing_wave, d);
  EXPECT_EQ(d.lane_mask, 0ULL);
  EXPECT_EQ(d.per_lane_addr[0], 0ULL);
}

TEST(RdnaAddrCalcTest, SmemBasePairCannotCrossWaveSgprBoundary) {
  amdgpu::GpuMemory mem("rdna4_smem_cross_wave_sgpr_mem");
  amdgpu::L2Cache l2("rdna4_smem_cross_wave_sgpr_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna4;
  cfg.num_wf_slots = 2;
  cfg.sgprs_per_wf = 105;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("rdna4_smem_cross_wave_sgpr_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *executing_wave = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  auto *adjacent_wave = cu->dispatch_wf(1, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(executing_wave, nullptr);
  ASSERT_NE(adjacent_wave, nullptr);
  ASSERT_EQ(adjacent_wave->sgpr_alloc().base, executing_wave->sgpr_alloc().base + cfg.sgprs_per_wf);

  const uint32_t base = adjacent_wave->sgpr_alloc().base - 1;
  cu->write_sgpr(base, 0x12345678u);
  cu->write_sgpr(adjacent_wave->sgpr_alloc().base, 0x00000002u);

  rdna4::SmemMachineInst inst{};
  inst.sbase = 52; // logical s[104:105], which straddles this 105-register block.
  inst.sdata = 4;
  inst.soffset = rdna4::OPR_SMEM_OFFSET_NULL;

  EXPECT_FALSE(rdna4::smem_calculate_address(inst, *executing_wave).has_value());

  rdna4::SLoadB32Smem load(reinterpret_cast<const rdna4::MachineInst *>(&inst));
  load.execute_impl(*executing_wave);
  EXPECT_EQ(load.data(), nullptr);
}

TEST(Gfx1250AddrCalcTest, VbufferStructuredStrideChecksIndexBounds) {
  amdgpu::GpuMemory mem("gfx1250_vbuffer_structured_stride_mem");
  amdgpu::L2Cache l2("gfx1250_vbuffer_structured_stride_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("gfx1250_vbuffer_structured_stride_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x3ULL);

  constexpr uint64_t kBase = 0x2'0000'1000ULL;
  constexpr uint32_t kNumBytes = 32;
  constexpr uint32_t kStride = 16;
  uint32_t vbase = wf->vgpr_alloc().base;
  write_gfx1250_buffer_resource(*cu, *wf, 40,
                                encode_gfx1250_buffer_resource(kBase, kNumBytes, kStride));
  cu->write_vgpr(vbase + 4, 0, 1);
  cu->write_vgpr(vbase + 4, 1, 2);

  cdna5::VbufferMachineInst inst{};
  inst.rsrc = 40;
  inst.soffset = cdna5::OPR_SREG_NULL;
  inst.offen = 0;
  inst.idxen = 1;
  inst.vaddr = 4;

  amdgpu::VectorMemState structured_state(amdgpu::GLOBAL_MEM);
  structured_state.elem_size = 4;
  structured_state.num_elems = 1;
  cdna5::mubuf_calculate_addresses(inst, *wf, structured_state);
  EXPECT_EQ(structured_state.exec_mask, 0x3ULL);
  EXPECT_EQ(structured_state.lane_mask, 0x1ULL);
  EXPECT_EQ(structured_state.per_lane_addr[0], kBase + kStride);
  EXPECT_EQ(structured_state.per_lane_addr[1], 0ULL);
}

TEST(Gfx1250AddrCalcTest, VbufferRawVectorCrossingsClampDwordsBeforeTheBound) {
  amdgpu::GpuMemory mem("gfx1250_vbuffer_partial_mem");
  amdgpu::L2Cache l2("gfx1250_vbuffer_partial_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("gfx1250_vbuffer_partial_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1ULL);

  constexpr uint64_t kBase = 0x2'0000'2000ULL;
  cdna5::VbufferMachineInst inst{};
  inst.rsrc = 40;
  inst.soffset = cdna5::OPR_SREG_NULL;

  write_gfx1250_buffer_resource(*cu, *wf, 40,
                                encode_gfx1250_buffer_resource(kBase, /*num_records=*/6));
  amdgpu::VectorMemState b64(amdgpu::GLOBAL_MEM);
  b64.elem_size = 4;
  b64.num_elems = 2;
  cdna5::mubuf_calculate_addresses(inst, *wf, b64);
  EXPECT_EQ(b64.lane_mask, 0ULL);
  expect_element_lane_masks(b64.element_lane_masks, {0ULL, 0ULL});

  write_gfx1250_buffer_resource(*cu, *wf, 40,
                                encode_gfx1250_buffer_resource(kBase, /*num_records=*/10));
  amdgpu::VectorMemState b96(amdgpu::GLOBAL_MEM);
  b96.elem_size = 4;
  b96.num_elems = 3;
  cdna5::mubuf_calculate_addresses(inst, *wf, b96);
  EXPECT_EQ(b96.lane_mask, 1ULL);
  expect_element_lane_masks(b96.element_lane_masks, {1ULL, 0ULL, 0ULL});

  amdgpu::VectorMemState b128(amdgpu::GLOBAL_MEM);
  b128.elem_size = 4;
  b128.num_elems = 4;
  cdna5::mubuf_calculate_addresses(inst, *wf, b128);
  EXPECT_EQ(b128.lane_mask, 1ULL);
  expect_element_lane_masks(b128.element_lane_masks, {1ULL, 0ULL, 0ULL, 0ULL});

  // Dense OFFEN mixes exact fits with 12, 8 and 4 bytes remaining.
  // A crossing of NUM_RECORDS has a different rule from a STRIDE crossing.
  wf->set_exec(UINT32_MAX);
  inst.offen = 1;
  inst.vaddr = 4;
  inst.ioffset = 4;
  for (uint32_t lane = 0; lane < 32; ++lane) {
    cu->write_vgpr(wf->vgpr_alloc().base + 4, lane, 44 + 4 * (lane % 4));
  }
  for (const bool structured : {false, true}) {
    write_gfx1250_buffer_resource(
        *cu, *wf, 40,
        encode_gfx1250_buffer_resource(kBase, structured ? 128 : 64, 64, 0, false, structured));
    cdna5::mubuf_calculate_addresses(inst, *wf, b128);
    if (structured) {
      EXPECT_EQ(b128.lane_mask, UINT32_MAX);
      expect_element_lane_masks(b128.element_lane_masks,
                                {UINT32_MAX, 0x77777777u, 0x33333333u, 0x11111111u});
    } else {
      EXPECT_EQ(b128.lane_mask, 0x77777777u);
      expect_element_lane_masks(b128.element_lane_masks,
                                {0x77777777u, 0x33333333u, 0x11111111u, 0x11111111u});
    }
    for (uint32_t lane = 0; lane < 32; ++lane) {
      const bool valid = structured || lane % 4 != 3;
      EXPECT_EQ(b128.per_lane_addr[lane], valid ? kBase + 48 + 4 * (lane % 4) : 0u);
    }
  }
}

TEST(Gfx1250AddrCalcTest, VbufferNegativeIoffsetCannotReachL1) {
  amdgpu::GpuMemory mem("gfx1250_vbuffer_negative_ioffset_mem");
  amdgpu::L2Cache l2("gfx1250_vbuffer_negative_ioffset_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("gfx1250_vbuffer_negative_ioffset_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1ULL);

  constexpr uint64_t kBase = 0x2'0000'2400ULL;
  write_gfx1250_buffer_resource(*cu, *wf, 40,
                                encode_gfx1250_buffer_resource(kBase, /*num_records=*/4));
  cdna5::VbufferMachineInst inst{};
  inst.rsrc = 40;
  inst.soffset = cdna5::OPR_SREG_NULL;
  inst.ioffset = 0x00FF'FFFCu; // -4 as a signed 24-bit VBUFFER IOFFSET.

  amdgpu::VectorMemState negative_ioffset_state(amdgpu::GLOBAL_MEM);
  negative_ioffset_state.elem_size = 4;
  negative_ioffset_state.num_elems = 2;
  cdna5::mubuf_calculate_addresses(inst, *wf, negative_ioffset_state);

  EXPECT_EQ(negative_ioffset_state.exec_mask, 1ULL);
  EXPECT_EQ(negative_ioffset_state.lane_mask, 0ULL);
  expect_element_lane_masks(negative_ioffset_state.element_lane_masks, {0ULL, 0ULL});
  EXPECT_EQ(negative_ioffset_state.per_lane_addr[0], 0ULL);
}

TEST(Gfx1250AddrCalcTest, VbufferSoffsetParticipatesInNumRecordsAndStrideBounds) {
  amdgpu::GpuMemory mem("gfx1250_vbuffer_soffset_bounds_mem");
  amdgpu::L2Cache l2("gfx1250_vbuffer_soffset_bounds_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("gfx1250_vbuffer_soffset_bounds_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1ULL);

  constexpr uint64_t kBase = 0x2'0000'2800ULL;
  write_gfx1250_buffer_resource(
      *cu, *wf, 40,
      encode_gfx1250_buffer_resource(kBase, /*num_records=*/16, /*raw_stride=*/16,
                                     /*stride_scale_encoding=*/0, /*swizzle=*/false,
                                     /*oob_select=*/true));

  cdna5::VbufferMachineInst inst{};
  inst.rsrc = 40;
  inst.soffset = 8;

  uint32_t sbase = wf->sgpr_alloc().base;
  cu->write_sgpr(sbase + 8, 8);
  amdgpu::VectorMemState exact_end(amdgpu::GLOBAL_MEM);
  exact_end.elem_size = 4;
  exact_end.num_elems = 2;
  cdna5::mubuf_calculate_addresses(inst, *wf, exact_end);
  EXPECT_EQ(exact_end.lane_mask, 1ULL);
  expect_element_lane_masks(exact_end.element_lane_masks, {1ULL, 1ULL});
  EXPECT_EQ(exact_end.per_lane_addr[0], kBase + 8);

  cu->write_sgpr(sbase + 8, 9);
  amdgpu::VectorMemState one_byte_over(amdgpu::GLOBAL_MEM);
  one_byte_over.elem_size = 4;
  one_byte_over.num_elems = 2;
  cdna5::mubuf_calculate_addresses(inst, *wf, one_byte_over);
  EXPECT_EQ(one_byte_over.lane_mask, 0ULL);
  expect_element_lane_masks(one_byte_over.element_lane_masks, {0ULL, 0ULL});
  EXPECT_EQ(one_byte_over.per_lane_addr[0], 0ULL);
}

TEST(Gfx1250AddrCalcTest, VbufferOobSelectAlsoChecksRecordStride) {
  amdgpu::GpuMemory mem("gfx1250_vbuffer_oob_select_mem");
  amdgpu::L2Cache l2("gfx1250_vbuffer_oob_select_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("gfx1250_vbuffer_oob_select_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1ULL);

  constexpr uint64_t kBase = 0x2'0000'3000ULL;
  write_gfx1250_buffer_resource(
      *cu, *wf, 40,
      encode_gfx1250_buffer_resource(kBase, /*num_records=*/64, /*raw_stride=*/8,
                                     /*stride_scale_encoding=*/0, /*swizzle=*/false,
                                     /*oob_select=*/true));
  cu->write_vgpr(wf->vgpr_alloc().base + 4, 0, 4);

  cdna5::VbufferMachineInst inst{};
  inst.rsrc = 40;
  inst.soffset = cdna5::OPR_SREG_NULL;
  inst.offen = 1;
  inst.vaddr = 4;

  amdgpu::VectorMemState oob_select_state(amdgpu::GLOBAL_MEM);
  oob_select_state.elem_size = 4;
  oob_select_state.num_elems = 2;
  cdna5::mubuf_calculate_addresses(inst, *wf, oob_select_state);
  EXPECT_EQ(oob_select_state.lane_mask, 1ULL);
  expect_element_lane_masks(oob_select_state.element_lane_masks, {1ULL, 0ULL});
}

TEST(Gfx1250AddrCalcTest, VbufferSwizzleDefersBoundsWithNoElementMasks) {
  amdgpu::GpuMemory mem("gfx1250_vbuffer_swizzle_mem");
  amdgpu::L2Cache l2("gfx1250_vbuffer_swizzle_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("gfx1250_vbuffer_swizzle_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1ULL);
  write_gfx1250_buffer_resource(
      *cu, *wf, 40,
      encode_gfx1250_buffer_resource(/*base=*/0x4000, /*num_records=*/0, /*raw_stride=*/16,
                                     /*stride_scale_encoding=*/0, /*swizzle=*/true));

  cdna5::VbufferMachineInst inst{};
  inst.rsrc = 40;
  inst.soffset = cdna5::OPR_SREG_NULL;

  amdgpu::VectorMemState swizzle_state(amdgpu::GLOBAL_MEM);
  swizzle_state.elem_size = 4;
  swizzle_state.num_elems = 4;
  cdna5::mubuf_calculate_addresses(inst, *wf, swizzle_state);
  EXPECT_EQ(swizzle_state.lane_mask, 1ULL);
  EXPECT_TRUE(swizzle_state.element_lane_masks.empty());
}

TEST(Gfx1250AddrCalcTest, VbufferSwizzleRearrangesIndexAndOffsetGroups) {
  amdgpu::GpuMemory mem("gfx1250_vbuffer_swizzle_groups_mem");
  amdgpu::L2Cache l2("gfx1250_vbuffer_swizzle_groups_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("gfx1250_vbuffer_swizzle_groups_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0xFULL);

  constexpr uint64_t kBase = 0x2'0000'1000ULL;
  constexpr uint32_t kStride = 64;
  write_gfx1250_buffer_resource(*cu, *wf, 40,
                                encode_gfx1250_buffer_resource(kBase, /*num_records=*/0, kStride,
                                                               /*stride_scale_encoding=*/0,
                                                               /*swizzle=*/true));

  constexpr std::array<uint32_t, 4> kIndexes = {31, 32, 1, 33};
  constexpr std::array<uint32_t, 4> kOffsets = {15, 15, 16, 31};
  constexpr std::array<uint64_t, 4> kExpectedOffsets = {511, 2063, 528, 2591};
  uint32_t vbase = wf->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < kIndexes.size(); ++lane) {
    cu->write_vgpr(vbase + 4, lane, kIndexes[lane]);
    cu->write_vgpr(vbase + 5, lane, kOffsets[lane]);
  }

  cdna5::VbufferMachineInst inst{};
  inst.rsrc = 40;
  inst.soffset = cdna5::OPR_SREG_NULL;
  inst.idxen = 1;
  inst.offen = 1;
  inst.vaddr = 4;

  amdgpu::VectorMemState state(amdgpu::GLOBAL_MEM);
  state.elem_size = 4;
  state.num_elems = 1;
  cdna5::mubuf_calculate_addresses(inst, *wf, state);
  EXPECT_EQ(state.exec_mask, 0xFULL);
  EXPECT_EQ(state.lane_mask, 0xFULL);
  EXPECT_TRUE(state.element_lane_masks.empty());
  for (uint32_t lane = 0; lane < kExpectedOffsets.size(); ++lane) {
    EXPECT_EQ(state.per_lane_addr[lane], kBase + kExpectedOffsets[lane]) << "lane " << lane;
  }
}

TEST(Gfx1250AddrCalcTest, VbufferSwizzlePreserves57BitBaseAndUsesLegalOffsets) {
  amdgpu::GpuMemory mem("gfx1250_vbuffer_swizzle_offsets_mem");
  amdgpu::L2Cache l2("gfx1250_vbuffer_swizzle_offsets_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("gfx1250_vbuffer_swizzle_offsets_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1ULL);

  constexpr uint64_t kBase = (uint64_t{1} << 56) | 0x1000;
  // Bit 56 of the 57-bit base is set, so accesses use its canonical form.
  constexpr uint64_t kAddress = 0xff00'0000'0000'1000ULL;
  constexpr uint32_t kStride = 64;
  constexpr uint32_t kSoffset = 5;
  constexpr uint32_t kIoffset = 11;
  constexpr uint32_t kIndex = 1;
  constexpr uint32_t kVoffset = 20;
  constexpr uint64_t kExpectedIndexedOffset = 528;
  constexpr uint64_t kExpectedOffsetOnlyOffset = 1028;
  write_gfx1250_buffer_resource(*cu, *wf, 40,
                                encode_gfx1250_buffer_resource(kBase, /*num_records=*/0, kStride,
                                                               /*stride_scale_encoding=*/0,
                                                               /*swizzle=*/true));
  uint32_t sbase = wf->sgpr_alloc().base;
  uint32_t vbase = wf->vgpr_alloc().base;
  cu->write_sgpr(sbase + 8, kSoffset);

  cdna5::VbufferMachineInst inst{};
  inst.rsrc = 40;
  inst.soffset = 8;
  inst.idxen = 1;
  inst.vaddr = 4;
  inst.ioffset = kIoffset;
  cu->write_vgpr(vbase + 4, 0, kIndex);

  amdgpu::VectorMemState indexed_state(amdgpu::GLOBAL_MEM);
  indexed_state.elem_size = 4;
  indexed_state.num_elems = 1;
  cdna5::mubuf_calculate_addresses(inst, *wf, indexed_state);
  EXPECT_EQ(indexed_state.per_lane_addr[0], kAddress + kExpectedIndexedOffset);

  inst.idxen = 0;
  inst.offen = 1;
  cu->write_vgpr(vbase + 4, 0, kVoffset);
  amdgpu::VectorMemState offset_state(amdgpu::GLOBAL_MEM);
  offset_state.elem_size = 4;
  offset_state.num_elems = 1;
  cdna5::mubuf_calculate_addresses(inst, *wf, offset_state);
  EXPECT_EQ(offset_state.per_lane_addr[0], kAddress + kExpectedOffsetOnlyOffset);

  inst.offen = 0;
  inst.soffset = cdna5::OPR_SREG_NULL;
  inst.ioffset = 0x7F'FFFFu;
  amdgpu::VectorMemState immediate_state(amdgpu::GLOBAL_MEM);
  immediate_state.elem_size = 4;
  immediate_state.num_elems = 1;
  cdna5::mubuf_calculate_addresses(inst, *wf, immediate_state);
  constexpr uint64_t kExpectedImmediateOffset = 268'434'959;
  EXPECT_EQ(immediate_state.per_lane_addr[0], kAddress + kExpectedImmediateOffset);
}

TEST(Gfx1250AddrCalcTest, VbufferStrideScaleAppliesToSwizzledAndLinearAddresses) {
  amdgpu::GpuMemory mem("gfx1250_vbuffer_stride_scale_mem");
  amdgpu::L2Cache l2("gfx1250_vbuffer_stride_scale_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("gfx1250_vbuffer_stride_scale_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1ULL);

  constexpr uint64_t kBase = 0x2'0000'1000ULL;
  constexpr uint64_t kNumRecords = uint64_t{1} << 20;
  constexpr uint32_t kRawStride = 16;
  constexpr uint32_t kIndex = 33;
  constexpr uint32_t kVoffset = 16;
  constexpr uint32_t kIndexStride = 32;
  constexpr uint32_t kElementSize = 16;
  constexpr std::array<uint32_t, 4> kStrideScales = {1, 4, 8, 32};
  uint32_t vbase = wf->vgpr_alloc().base;
  cu->write_vgpr(vbase + 4, 0, kIndex);
  cu->write_vgpr(vbase + 5, 0, kVoffset);

  cdna5::VbufferMachineInst inst{};
  inst.rsrc = 40;
  inst.soffset = cdna5::OPR_SREG_NULL;
  inst.idxen = 1;
  inst.offen = 1;
  inst.vaddr = 4;

  for (uint32_t scale_encoding = 0; scale_encoding < kStrideScales.size(); ++scale_encoding) {
    uint32_t stride = kRawStride * kStrideScales[scale_encoding];

    write_gfx1250_buffer_resource(*cu, *wf, 40,
                                  encode_gfx1250_buffer_resource(kBase, kNumRecords, kRawStride,
                                                                 scale_encoding,
                                                                 /*swizzle=*/true));
    amdgpu::VectorMemState swizzled(amdgpu::GLOBAL_MEM);
    swizzled.elem_size = 4;
    swizzled.num_elems = 1;
    cdna5::mubuf_calculate_addresses(inst, *wf, swizzled);
    EXPECT_EQ(swizzled.per_lane_addr[0],
              kBase + (stride + kElementSize) * kIndexStride + kElementSize)
        << "scale encoding " << scale_encoding;

    write_gfx1250_buffer_resource(
        *cu, *wf, 40,
        encode_gfx1250_buffer_resource(kBase, kNumRecords, kRawStride, scale_encoding));
    amdgpu::VectorMemState linear(amdgpu::GLOBAL_MEM);
    linear.elem_size = 4;
    linear.num_elems = 1;
    cdna5::mubuf_calculate_addresses(inst, *wf, linear);
    EXPECT_EQ(linear.per_lane_addr[0], kBase + kIndex * stride + kVoffset)
        << "scale encoding " << scale_encoding;
  }
}

TEST(Gfx1250AddrCalcTest, VbufferAtomicChecksWholePayload) {
  amdgpu::GpuMemory mem("gfx1250_vbuffer_atomic_oob_mem");
  amdgpu::L2Cache l2("gfx1250_vbuffer_atomic_oob_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna5;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 16;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("gfx1250_vbuffer_atomic_oob_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, 128, 16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1ULL);
  write_gfx1250_buffer_resource(*cu, *wf, 40,
                                encode_gfx1250_buffer_resource(/*base=*/0x5000, /*num_records=*/6));

  cdna5::VbufferMachineInst inst{};
  inst.rsrc = 40;
  inst.soffset = cdna5::OPR_SREG_NULL;

  amdgpu::VectorMemState atomic_state(amdgpu::GLOBAL_MEM);
  atomic_state.elem_size = 8;
  atomic_state.num_elems = 1;
  atomic_state.atomic_op = amdgpu::AtomicOp::ADD;
  cdna5::mubuf_calculate_addresses(inst, *wf, atomic_state);
  EXPECT_EQ(atomic_state.lane_mask, 0ULL);
  expect_element_lane_masks(atomic_state.element_lane_masks, {0ULL});
  EXPECT_EQ(atomic_state.per_lane_addr[0], 0ULL);
}

constexpr uint32_t kGfx9DataFormat32 = 4u << 15; // V# word3 DATA_FORMAT = 32
constexpr uint32_t kGfx9AddTidEnable = 1u << 23; // V# word3 ADD_TID_ENABLE

std::array<uint32_t, 4> encode_gfx9_buffer_resource(uint64_t base, uint32_t num_records,
                                                    uint32_t stride = 0,
                                                    uint32_t word3 = kGfx9DataFormat32,
                                                    bool swizzle_enable = false) {
  return {static_cast<uint32_t>(base),
          (static_cast<uint32_t>(base >> 32) & 0xFFFFu) | ((stride & 0x3FFFu) << 16) |
              (static_cast<uint32_t>(swizzle_enable) << 31),
          num_records, word3};
}

/// One CDNA wave with a GFX9 V# at s[40:43]; MUBUF VADDR starts at v4.
struct CdnaBufferWave {
  static constexpr uint32_t kSrd = 40;
  static constexpr uint32_t kSoffset = 8;

  explicit CdnaBufferWave(rocjitsu::IsaFamily arch) {
    rocjitsu::test::initialize_compute_unit(cu, "cdna_mubuf_cu",
                                            {.arch = arch,
                                             .num_wf_slots = 1,
                                             .sgprs_per_wf = 128,
                                             .vgprs_per_wf = 16,
                                             .lds_size_kb = 64},
                                            &mem, &l2);
    if (!cu) {
      return;
    }
    wf = cu->dispatch_wf(0, 0, 128, 16);
  }

  void set_resource(const std::array<uint32_t, 4> &resource) {
    for (uint32_t i = 0; i < resource.size(); ++i) {
      cu->write_sgpr(wf->sgpr_alloc().base + kSrd + i, resource[i]);
    }
  }
  void set_soffset(uint32_t value) { cu->write_sgpr(wf->sgpr_alloc().base + kSoffset, value); }
  // Lane i of v[vgpr] = values[i]; EXEC covers exactly those lanes.
  void set_lanes(uint32_t vgpr, std::initializer_list<uint32_t> values) {
    uint32_t lane = 0;
    for (uint32_t value : values) {
      cu->write_vgpr(wf->vgpr_alloc().base + vgpr, lane++, value);
    }
    wf->set_exec((1ULL << values.size()) - 1);
  }
  // Every lane of v[vgpr] = value; EXEC covers the whole wave.
  void set_all_lanes(uint32_t vgpr, uint32_t value) {
    for (uint32_t lane = 0; lane < 64; ++lane) {
      cu->write_vgpr(wf->vgpr_alloc().base + vgpr, lane, value);
    }
    wf->set_exec(~0ULL);
  }

  amdgpu::GpuMemory mem{"cdna_mubuf_mem"};
  amdgpu::L2Cache l2{"cdna_mubuf_l2"};
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  amdgpu::Wavefront *wf = nullptr;
};

cdna4::MubufMachineInst cdna_mubuf_offen_inst(uint32_t op) {
  cdna4::MubufMachineInst inst{};
  inst.op = op;
  inst.srsrc = CdnaBufferWave::kSrd / 4;
  inst.soffset = 0x80;
  inst.offen = 1;
  inst.vaddr = 4;
  return inst;
}

cdna4::MtbufMachineInst cdna_mtbuf_inst(uint32_t op, bool offen) {
  cdna4::MtbufMachineInst inst{};
  inst.op = op;
  inst.srsrc = CdnaBufferWave::kSrd / 4;
  inst.soffset = 0x80;
  inst.offen = offen;
  inst.vaddr = 4;
  return inst;
}

amdgpu::VectorMemState cdna_mubuf_addresses(const cdna4::MubufMachineInst &inst,
                                            amdgpu::Wavefront &wf, uint32_t elem_size,
                                            uint32_t num_elems,
                                            amdgpu::AtomicOp atomic_op = amdgpu::AtomicOp::NONE) {
  amdgpu::VectorMemState d(amdgpu::GLOBAL_MEM);
  d.elem_size = elem_size;
  d.num_elems = num_elems;
  d.atomic_op = atomic_op;
  amdgpu::addr_calc::mubuf_calculate_addresses(inst, wf, d);
  return d;
}

constexpr uint64_t kCdnaBufferBase = 0x2'0000'1000ULL;

TEST(CdnaAddrCalcTest, Mi100RawBoundsExcludeSoffsetAndSwizzleIsIndependentOfAddTid) {
  CdnaBufferWave wave(rocjitsu::IsaFamily::Cdna1);
  ASSERT_NE(wave.wf, nullptr);
  wave.set_lanes(4, {0, 4});
  wave.set_soffset(4);
  wave.set_resource(encode_gfx9_buffer_resource(kCdnaBufferBase, 4));
  auto inst = cdna_mubuf_offen_inst(cdna4::kBufferLoadDwordMubuf);
  inst.soffset = CdnaBufferWave::kSoffset;
  auto raw = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
  EXPECT_EQ(raw.lane_mask, 1u);
  EXPECT_EQ(raw.per_lane_addr[0], kCdnaBufferBase + 4);

  wave.set_lanes(4, {1, 1});
  wave.set_soffset(0);
  wave.set_resource(encode_gfx9_buffer_resource(kCdnaBufferBase, 8, 16, kGfx9DataFormat32, true));
  inst.idxen = 1;
  inst.offen = 0;
  auto swizzled = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
  EXPECT_TRUE(swizzled.scratch_swizzle);
  EXPECT_EQ(swizzled.per_lane_addr[0], kCdnaBufferBase + 4);
  EXPECT_EQ(swizzled.per_lane_addr[1], kCdnaBufferBase + 4);

  wave.set_resource(encode_gfx9_buffer_resource(kCdnaBufferBase, 8, 16, kGfx9AddTidEnable));
  auto linear = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
  EXPECT_FALSE(linear.scratch_swizzle);
  EXPECT_EQ(linear.per_lane_addr[0], kCdnaBufferBase + 16);
  EXPECT_EQ(linear.per_lane_addr[1], kCdnaBufferBase + 32);
}

TEST(CdnaAddrCalcTest, Mi100PrivateBoundsClipOnlyPrivateLanes) {
  CdnaBufferWave wave(rocjitsu::IsaFamily::Cdna1);
  ASSERT_NE(wave.wf, nullptr);
  constexpr uint64_t aperture = uint64_t{0x10000} << 32;
  wave.wf->set_scratch_base(0x20000);
  wave.wf->set_scratch_lane_size(16);
  wave.wf->set_apertures(0, 0, aperture, aperture + UINT32_MAX, /*override_launch=*/true);
  wave.set_lanes(4, {12, 13, 16, 16});
  wave.set_lanes(5, {0x10000, 0x10000, 0x10000, 0x10001});
  for (unsigned segment : {0u, 1u}) {
    cdna4::FlatMachineInst inst{};
    inst.seg = segment;
    inst.addr = 4;
    inst.saddr = 127;
    amdgpu::VectorMemState state(amdgpu::GLOBAL_MEM);
    state.elem_size = 4;
    state.num_elems = 1;
    amdgpu::addr_calc::flat_calculate_addresses<amdgpu::addr_calc::ScratchAddressMode::LegacyCdna>(
        inst, *wave.wf, state);
    EXPECT_EQ(state.exec_mask, 15u);
    EXPECT_EQ(state.lane_mask, segment == 0 ? 9u : 1u);
    EXPECT_EQ(state.per_lane_addr[0], 0x20000u + 12u * wave.wf->wf_size());
    if (segment == 0) {
      EXPECT_EQ(state.per_lane_addr[3], (uint64_t{0x10001} << 32) + 16);
    }
  }
}

TEST(CdnaAddrCalcTest, GlobalScalarBaseUsesUnsignedVoffsetAndSignedImmediate) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                                   rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    CdnaBufferWave wave(arch);
    ASSERT_NE(wave.wf, nullptr) << arch;
    constexpr uint64_t kScalarBase = 0x1'0000'0000ULL;
    wave.cu->write_sgpr(wave.wf->sgpr_alloc().base + 4, static_cast<uint32_t>(kScalarBase));
    wave.cu->write_sgpr(wave.wf->sgpr_alloc().base + 5, static_cast<uint32_t>(kScalarBase >> 32));
    constexpr std::array<uint32_t, 4> kLow = {0, 0x8000'0000u, 0x1234'5678u, 0xFFFF'FFFFu};
    constexpr std::array<uint32_t, 4> kHigh = {3, 4, 5, 6};
    const uint32_t vbase = wave.wf->vgpr_alloc().base;
    for (uint32_t lane = 0; lane < kLow.size(); ++lane) {
      wave.cu->write_vgpr(vbase, lane, kLow[lane]);
      wave.cu->write_vgpr(vbase + 1, lane, kHigh[lane]);
    }
    wave.wf->set_exec(0xBu); // Lane 2 is inactive.
    for (bool scalar_base : {false, true}) {
      for (int32_t immediate : {-4096, -4, 0, 4095}) {
        SCOPED_TRACE(testing::Message() << "arch=" << arch << " scalar_base=" << scalar_base
                                        << " immediate=" << immediate);
        cdna4::FlatMachineInst inst{};
        inst.seg = 2;
        inst.saddr = scalar_base ? 4 : 0x7F;
        inst.offset = static_cast<uint32_t>(immediate) & 0xFFFu;
        inst.pad_12 = (static_cast<uint32_t>(immediate) >> 12) & 1u;
        amdgpu::VectorMemState d(amdgpu::GLOBAL_MEM);
        d.elem_size = 4;
        d.num_elems = 1;
        amdgpu::addr_calc::flat_calculate_addresses(inst, *wave.wf, d);
        EXPECT_EQ(d.exec_mask, 0xBu);
        EXPECT_EQ(d.lane_mask, 0xBu);
        for (uint32_t lane = 0; lane < kLow.size(); ++lane) {
          if (lane == 2) {
            EXPECT_EQ(d.per_lane_addr[lane], 0u);
            continue;
          }
          const uint64_t address =
              scalar_base ? kScalarBase + kLow[lane] : (uint64_t{kHigh[lane]} << 32) | kLow[lane];
          EXPECT_EQ(d.per_lane_addr[lane], address + immediate) << "lane " << lane;
        }
      }
    }
  }
}

TEST(CdnaAddrCalcTest, Gfx9BufferElemsInRange) {
  // ({add_tid_enable, idxen, stride, num_records, index, byte_offset}, elem_size, num_elems)
  constexpr auto in_range = amdgpu::addr_calc::gfx9_buffer_elems_in_range;
  // Byte check: element i is in range iff byte_offset + (i + 1) * elem_size <= NUM_RECORDS.
  static_assert(in_range({false, false, 0, 120, 0, 104}, 4, 4) == 4);
  static_assert(in_range({false, false, 0, 120, 0, 108}, 4, 4) == 3);
  static_assert(in_range({false, false, 0, 120, 0, 116}, 4, 1) == 1);
  static_assert(in_range({false, false, 0, 120, 0, 117}, 4, 1) == 0);
  static_assert(in_range({false, false, 0, 120, 0, 119}, 1, 1) == 1);
  static_assert(in_range({false, false, 0, 0, 0, 0}, 4, 1) == 0);
  static_assert(in_range({false, false, 0, ~0u, 0, 0x1'0000'0010ULL}, 4, 1) == 0);
  static_assert(in_range({false, false, 16, 4, 0, 16}, 4, 1) == 0);
  // IDXEN && STRIDE != 0: index check only.
  static_assert(in_range({false, true, 16, 4, 3, 1000}, 4, 4) == 4);
  static_assert(in_range({false, true, 16, 4, 4, 0}, 4, 4) == 0);
  static_assert(in_range({false, true, 0, 120, 0, 120}, 4, 1) == 0);
  // ADD_TID_ENABLE && !IDXEN: unchecked.
  static_assert(in_range({true, false, 0, 0, 0, 1u << 20}, 4, 2) == 2);
  static_assert(in_range({true, true, 16, 4, 4, 0}, 4, 1) == 0);
}

TEST(CdnaAddrCalcTest, MubufInvalidResourceDisablesRawAndAtomicAccesses) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                                   rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    CdnaBufferWave wave(arch);
    ASSERT_NE(wave.wf, nullptr);
    wave.set_lanes(4, {0, 4});
    for (uint32_t word3 : {0u, kGfx9DataFormat32}) {
      wave.set_resource(encode_gfx9_buffer_resource(/*base=*/0x10, /*num_records=*/~0u,
                                                    /*stride=*/4, word3));
      for (uint32_t op : {cdna4::kBufferLoadDwordMubuf, cdna4::kBufferStoreDwordMubuf,
                          cdna4::kBufferAtomicAddMubuf, cdna4::kBufferLoadDwordx4Mubuf}) {
        SCOPED_TRACE(op);
        const bool atomic = op == cdna4::kBufferAtomicAddMubuf;
        const uint32_t count = op == cdna4::kBufferLoadDwordx4Mubuf ? 4 : 1;
        auto addresses =
            cdna_mubuf_addresses(cdna_mubuf_offen_inst(op), *wave.wf, 4, count,
                                 atomic ? amdgpu::AtomicOp::ADD : amdgpu::AtomicOp::NONE);
        EXPECT_EQ(addresses.exec_mask, 0x3ULL);
        EXPECT_EQ(addresses.lane_mask, word3 ? 0x3ULL : 0ULL);
        EXPECT_EQ(addresses.per_lane_addr[0], word3 ? 0x10u : 0u);
      }
    }
  }
}

TEST(CdnaAddrCalcTest, MubufRangeCheckCountsSoffsetAndInstOffset) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    CdnaBufferWave wave(arch);
    ASSERT_NE(wave.wf, nullptr) << arch;
    wave.set_resource(encode_gfx9_buffer_resource(kCdnaBufferBase, /*num_records=*/120));
    auto inst = cdna_mubuf_offen_inst(cdna4::kBufferLoadDwordMubuf);

    wave.set_lanes(4, {0, 116, 117, 120, 0xFFFF'FF80u});
    auto exact_end = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
    EXPECT_EQ(exact_end.lane_mask, 0x3ULL) << arch;
    EXPECT_TRUE(exact_end.element_lane_masks.empty()) << arch;
    EXPECT_EQ(exact_end.per_lane_addr[1], kCdnaBufferBase + 116) << arch;
    EXPECT_EQ(exact_end.per_lane_addr[2], 0u) << arch;

    wave.set_soffset(64);
    inst.soffset = CdnaBufferWave::kSoffset;
    wave.set_lanes(4, {52, 56});
    auto with_soffset = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
    EXPECT_EQ(with_soffset.lane_mask, 0x1ULL) << arch;
    EXPECT_EQ(with_soffset.per_lane_addr[0], kCdnaBufferBase + 64 + 52) << arch;

    inst.soffset = 0x80;
    inst.offset = 4;
    wave.set_lanes(4, {112, 116});
    auto with_inst_offset = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
    EXPECT_EQ(with_inst_offset.lane_mask, 0x1ULL) << arch;
    EXPECT_EQ(with_inst_offset.per_lane_addr[0], kCdnaBufferBase + 116) << arch;
  }
}

TEST(CdnaAddrCalcTest, DenseMubufPreservesWrappedOffsetsAndPartialLanes) {
  constexpr uint64_t kBase = (uint64_t{1} << 48) - 32;
  constexpr std::array<uint32_t, 4> kOffsets{0xFFFF'FFFCu, 44, 52, 60};
  for (const auto arch : {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    CdnaBufferWave wave(arch);
    ASSERT_NE(wave.wf, nullptr);
    wave.set_resource(encode_gfx9_buffer_resource(kBase, 64));
    wave.set_soffset(8);
    wave.wf->set_exec(UINT64_MAX);
    auto inst = cdna_mubuf_offen_inst(cdna4::kBufferLoadDwordx4Mubuf);
    inst.offset = 4;
    inst.soffset = CdnaBufferWave::kSoffset;
    for (uint32_t lane = 0; lane < 64; ++lane) {
      wave.cu->write_vgpr(wave.wf->vgpr_alloc().base + 4, lane, kOffsets[lane % 4]);
    }
    const auto data = cdna_mubuf_addresses(inst, *wave.wf, 4, 4);
    // The checked offsets exclude SOFFSET on MI100. Addresses include it on both.
    const bool mi100 = arch == rocjitsu::IsaFamily::Cdna1;
    const uint64_t first = mi100 ? 0x7777777777777777ULL : 0x3333333333333333ULL;
    const uint64_t last = mi100 ? 0x3333333333333333ULL : 0x1111111111111111ULL;
    EXPECT_EQ(data.lane_mask, first);
    expect_element_lane_masks(data.element_lane_masks, {first, first, last, last});
    const std::array<uint64_t, 4> addresses{UINT64_MAX - 23, 24, mi100 ? 32u : 0u, 0};
    for (uint32_t lane = 0; lane < 64; ++lane) {
      EXPECT_EQ(data.per_lane_addr[lane], addresses[lane % 4]) << lane;
    }
  }
}

TEST(CdnaAddrCalcTest, LinearMubufWrapsIndexedByteOffsetBeforeAddingSoffset) {
  for (const auto arch : {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                          rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    CdnaBufferWave wave(arch);
    ASSERT_NE(wave.wf, nullptr);
    wave.set_resource(encode_gfx9_buffer_resource(kCdnaBufferBase, UINT32_MAX, /*stride=*/8));
    auto inst = cdna_mubuf_offen_inst(cdna4::kBufferLoadDwordx2Mubuf);
    inst.idxen = 1;
    inst.soffset = CdnaBufferWave::kSoffset;
    wave.set_soffset(8);

    // Lane 0 reaches 4 GiB only after adding SOFFSET. Lanes 1 and 2 reach it
    // by increasing the index or the vector offset. Lane 3 overflows the product alone.
    wave.set_lanes(4, {0, 1, 0x1fff'ffffu, 0x2000'0000u});
    wave.set_lanes(5, {0xffff'fff8u, 0xffff'fff8u, 8, 0});
    const auto data = cdna_mubuf_addresses(inst, *wave.wf, 4, 2);
    EXPECT_EQ(data.lane_mask, 0xfu);
    EXPECT_EQ(data.per_lane_addr[0], kCdnaBufferBase + (uint64_t{1} << 32));
    for (unsigned lane : {1u, 2u, 3u}) {
      EXPECT_EQ(data.per_lane_addr[lane], kCdnaBufferBase + 8) << lane;
    }
  }
}

TEST(CdnaAddrCalcTest, MubufRangeCheckWrapsVoffsetPlusInstOffset) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    CdnaBufferWave wave(arch);
    ASSERT_NE(wave.wf, nullptr) << arch;
    wave.set_resource(encode_gfx9_buffer_resource(kCdnaBufferBase, /*num_records=*/65536));
    auto inst = cdna_mubuf_offen_inst(cdna4::kBufferLoadDwordMubuf);
    wave.set_lanes(4, {0xFFFF'FFF0u});

    // VOFFSET + inst_offset wraps to 32 bits: byte 16.
    inst.offset = 32;
    auto wrapped = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
    EXPECT_EQ(wrapped.lane_mask, 0x1ULL) << arch;
    EXPECT_EQ(wrapped.per_lane_addr[0], kCdnaBufferBase + 16) << arch;

    // VOFFSET + SOFFSET does not wrap.
    inst.offset = 0;
    inst.soffset = CdnaBufferWave::kSoffset;
    wave.set_soffset(32);
    EXPECT_EQ(cdna_mubuf_addresses(inst, *wave.wf, 4, 1).lane_mask, 0u) << arch;

    // The wrapped offset is what NUM_RECORDS is checked against: 28 + 4 <= 32 < 32 + 4.
    wave.set_resource(encode_gfx9_buffer_resource(kCdnaBufferBase, /*num_records=*/32));
    inst.soffset = 0x80;
    inst.offset = 44;
    EXPECT_EQ(cdna_mubuf_addresses(inst, *wave.wf, 4, 1).lane_mask, 0x1ULL) << arch;
    inst.offset = 48;
    EXPECT_EQ(cdna_mubuf_addresses(inst, *wave.wf, 4, 1).lane_mask, 0u) << arch;
  }
}

TEST(CdnaAddrCalcTest, MubufRangeCheckClampsDwordsIndependently) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    CdnaBufferWave wave(arch);
    ASSERT_NE(wave.wf, nullptr) << arch;
    wave.set_resource(encode_gfx9_buffer_resource(kCdnaBufferBase, /*num_records=*/120));
    wave.set_lanes(4, {104, 108, 112, 116, 120});
    for (uint32_t op : {cdna4::kBufferLoadDwordx4Mubuf, cdna4::kBufferStoreDwordx4Mubuf}) {
      auto dwordx4 = cdna_mubuf_addresses(cdna_mubuf_offen_inst(op), *wave.wf, 4, 4);
      EXPECT_EQ(dwordx4.lane_mask, 0xFULL) << arch << " op " << op;
      expect_element_lane_masks(dwordx4.element_lane_masks, {0xFULL, 0x7ULL, 0x3ULL, 0x1ULL});
      EXPECT_EQ(dwordx4.per_lane_addr[3], kCdnaBufferBase + 116) << arch << " op " << op;
      EXPECT_EQ(dwordx4.per_lane_addr[4], 0u) << arch << " op " << op;
    }
  }
}

TEST(CdnaAddrCalcTest, MubufFormatAtomicAndMtbufCheckWholePayload) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    CdnaBufferWave wave(arch);
    ASSERT_NE(wave.wf, nullptr) << arch;
    wave.set_resource(encode_gfx9_buffer_resource(kCdnaBufferBase, /*num_records=*/120));
    wave.set_lanes(4, {104, 108});
    auto format_xyzw = cdna_mubuf_addresses(
        cdna_mubuf_offen_inst(cdna4::kBufferLoadFormatXyzwMubuf), *wave.wf, 4, 4);
    EXPECT_EQ(format_xyzw.lane_mask, 0x1ULL) << arch;
    EXPECT_TRUE(format_xyzw.element_lane_masks.empty()) << arch;

    amdgpu::VectorMemState tbuffer_xyzw(amdgpu::GLOBAL_MEM);
    tbuffer_xyzw.elem_size = 4;
    tbuffer_xyzw.num_elems = 4;
    amdgpu::addr_calc::mtbuf_calculate_addresses(
        cdna_mtbuf_inst(cdna4::kTbufferLoadFormatXyzwMtbuf, /*offen=*/true), *wave.wf,
        tbuffer_xyzw);
    EXPECT_EQ(tbuffer_xyzw.lane_mask, 0x1ULL) << arch;
    EXPECT_TRUE(tbuffer_xyzw.element_lane_masks.empty()) << arch;

    wave.set_resource(encode_gfx9_buffer_resource(kCdnaBufferBase, /*num_records=*/116));
    wave.set_lanes(4, {104, 112});
    auto atomic_x2 = cdna_mubuf_addresses(cdna_mubuf_offen_inst(cdna4::kBufferAtomicAddX2Mubuf),
                                          *wave.wf, 8, 1, amdgpu::AtomicOp::ADD);
    EXPECT_EQ(atomic_x2.lane_mask, 0x1ULL) << arch;
    EXPECT_TRUE(atomic_x2.element_lane_masks.empty()) << arch;
    EXPECT_EQ(atomic_x2.per_lane_addr[1], 0u) << arch;
  }
}

TEST(CdnaAddrCalcTest, MubufStructuredChecksIndexOnly) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    CdnaBufferWave wave(arch);
    ASSERT_NE(wave.wf, nullptr) << arch;
    wave.set_resource(
        encode_gfx9_buffer_resource(kCdnaBufferBase, /*num_records=*/4, /*stride=*/16));
    auto inst = cdna_mubuf_offen_inst(cdna4::kBufferLoadDwordMubuf);

    // IDXEN: index < NUM_RECORDS; the offset is not checked against the stride.
    inst.idxen = 1;
    wave.set_lanes(4, {3, 4});
    wave.set_lanes(5, {252, 0});
    auto indexed = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
    EXPECT_EQ(indexed.lane_mask, 0x1ULL) << arch;
    EXPECT_EQ(indexed.per_lane_addr[0], kCdnaBufferBase + 3 * 16 + 252) << arch;

    // OFFEN only: byte check against NUM_RECORDS despite STRIDE != 0.
    inst.idxen = 0;
    wave.set_lanes(4, {0, 4});
    auto offset_only = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
    EXPECT_EQ(offset_only.lane_mask, 0x1ULL) << arch;
    EXPECT_EQ(offset_only.per_lane_addr[0], kCdnaBufferBase) << arch;
  }
}

TEST(CdnaAddrCalcTest, MubufAddTidAddsLaneTimesStride) {
  constexpr std::array<uint32_t, 4> kLanes = {0, 1, 17, 63};
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    CdnaBufferWave wave(arch);
    ASSERT_NE(wave.wf, nullptr) << arch;
    // STRIDE 4, NUM_RECORDS 16, ADD_TID_ENABLE, DATA_FORMAT 0: base + 4 * lane, unchecked.
    wave.set_resource(encode_gfx9_buffer_resource(kCdnaBufferBase, /*num_records=*/16,
                                                  /*stride=*/4, kGfx9AddTidEnable));
    wave.wf->set_exec(~0ULL);
    auto inst = cdna_mubuf_offen_inst(cdna4::kBufferLoadDwordMubuf);
    inst.offen = 0;
    for (uint32_t op : {cdna4::kBufferLoadDwordMubuf, cdna4::kBufferStoreDwordMubuf}) {
      inst.op = op;
      auto no_vaddr = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
      EXPECT_EQ(no_vaddr.lane_mask, ~0ULL) << arch << " op " << op;
      EXPECT_TRUE(no_vaddr.element_lane_masks.empty()) << arch << " op " << op;
      EXPECT_FALSE(no_vaddr.scratch_swizzle) << arch << " op " << op;
      for (uint32_t lane : kLanes) {
        EXPECT_EQ(no_vaddr.per_lane_addr[lane], kCdnaBufferBase + 4 * lane) << arch << " op " << op;
      }
    }
    inst.op = cdna4::kBufferLoadDwordMubuf;
    inst.offen = 1;
    wave.set_all_lanes(4, 256);
    auto with_voffset = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
    EXPECT_EQ(with_voffset.lane_mask, ~0ULL) << arch;
    for (uint32_t lane : kLanes) {
      EXPECT_EQ(with_voffset.per_lane_addr[lane], kCdnaBufferBase + 256 + 4 * lane) << arch;
    }

    // DATA_FORMAT extends STRIDE to 18 bits for non-format ops only; MTBUF keeps 14 bits.
    wave.set_resource(encode_gfx9_buffer_resource(kCdnaBufferBase, /*num_records=*/16,
                                                  /*stride=*/4, kGfx9AddTidEnable | 1u << 15));
    inst.offen = 0;
    auto dfmt_stride = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
    inst.op = cdna4::kBufferLoadFormatXMubuf;
    auto format_x = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
    amdgpu::VectorMemState tbuffer_x(amdgpu::GLOBAL_MEM);
    tbuffer_x.elem_size = 4;
    tbuffer_x.num_elems = 1;
    amdgpu::addr_calc::mtbuf_calculate_addresses(
        cdna_mtbuf_inst(cdna4::kTbufferLoadFormatXMtbuf, /*offen=*/false), *wave.wf, tbuffer_x);
    EXPECT_EQ(format_x.lane_mask, ~0ULL) << arch;
    EXPECT_EQ(tbuffer_x.lane_mask, ~0ULL) << arch;
    for (uint32_t lane : kLanes) {
      EXPECT_EQ(dfmt_stride.per_lane_addr[lane], kCdnaBufferBase + 16388 * lane) << arch;
      EXPECT_EQ(format_x.per_lane_addr[lane], kCdnaBufferBase + 4 * lane) << arch;
      EXPECT_EQ(tbuffer_x.per_lane_addr[lane], kCdnaBufferBase + 4 * lane) << arch;
    }

    // IDXEN: index * 14-bit STRIDE and no lane term.
    inst.op = cdna4::kBufferLoadDwordMubuf;
    inst.idxen = 1;
    wave.set_all_lanes(4, 1);
    auto indexed = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
    EXPECT_EQ(indexed.lane_mask, ~0ULL) << arch;
    for (uint32_t lane : kLanes) {
      EXPECT_EQ(indexed.per_lane_addr[lane], kCdnaBufferBase + 4) << arch;
    }
    // ADD_TID keeps DATA_FORMAT 0 bound even when IDXEN suppresses lane addition.
    wave.set_resource(encode_gfx9_buffer_resource(kCdnaBufferBase, /*num_records=*/16,
                                                  /*stride=*/4, kGfx9AddTidEnable));
    auto indexed_zero_format = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
    EXPECT_EQ(indexed_zero_format.lane_mask, ~0ULL) << arch;
    for (uint32_t lane : kLanes) {
      EXPECT_EQ(indexed_zero_format.per_lane_addr[lane], kCdnaBufferBase + 4) << arch;
    }
  }
}

TEST(CdnaAddrCalcTest, MubufSwizzledAddTidScratchLayout) {
  constexpr std::array<uint32_t, 4> kLanes = {0, 1, 17, 63};
  // dst_sel xyzw, uint, DATA_FORMAT 32, INDEX_STRIDE 64, ADD_TID_ENABLE: a swizzled scratch V#.
  constexpr uint32_t kScratchWord3 = 0x00EA4FACu;
  constexpr uint32_t kIndexStride16 = 1u << 21;
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    CdnaBufferWave wave(arch);
    ASSERT_NE(wave.wf, nullptr) << arch;
    wave.set_resource(encode_gfx9_buffer_resource(kCdnaBufferBase, /*num_records=*/1u << 20,
                                                  /*stride=*/0, kScratchWord3,
                                                  /*swizzle_enable=*/true));
    auto inst = cdna_mubuf_offen_inst(cdna4::kBufferLoadDwordMubuf);
    // offset / 4 selects a row of INDEX_STRIDE dwords, the lane a dword within it.
    for (auto [voffset, row] : {std::pair{0u, 0u}, {4u, 256u}, {8u, 512u}, {256u, 16384u}}) {
      wave.set_all_lanes(4, voffset);
      auto swizzled = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
      EXPECT_EQ(swizzled.lane_mask, ~0ULL) << arch << " voffset " << voffset;
      EXPECT_TRUE(swizzled.scratch_swizzle) << arch << " voffset " << voffset;
      EXPECT_FALSE(swizzled.requires_scratch_backing) << arch << " voffset " << voffset;
      EXPECT_EQ(swizzled.scratch_lane_mask, ~0ULL) << arch << " voffset " << voffset;
      EXPECT_EQ(swizzled.scratch_addr_stride, 256u) << arch << " voffset " << voffset;
      for (uint32_t lane : kLanes) {
        EXPECT_EQ(swizzled.per_lane_addr[lane], kCdnaBufferBase + row + 4 * lane)
            << arch << " voffset " << voffset;
      }
    }
    inst.offen = 0;
    inst.offset = 4;
    auto inst_offset = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
    for (uint32_t lane : kLanes) {
      EXPECT_EQ(inst_offset.per_lane_addr[lane], kCdnaBufferBase + 256 + 4 * lane) << arch;
    }
    // dwordx2: the second dword of each lane is one row (scratch_addr_stride) further on.
    wave.set_all_lanes(4, 0);
    auto dwordx2 =
        cdna_mubuf_addresses(cdna_mubuf_offen_inst(cdna4::kBufferLoadDwordx2Mubuf), *wave.wf, 4, 2);
    EXPECT_EQ(dwordx2.lane_mask, ~0ULL) << arch;
    EXPECT_TRUE(dwordx2.scratch_swizzle) << arch;
    EXPECT_EQ(dwordx2.scratch_addr_stride, 256u) << arch;
    for (uint32_t lane : kLanes) {
      EXPECT_EQ(dwordx2.per_lane_addr[lane], kCdnaBufferBase + 4 * lane) << arch;
    }

    // INDEX_STRIDE 16: lane / 16 steps by STRIDE rows; DATA_FORMAT 0 keeps STRIDE at 256.
    wave.set_resource(encode_gfx9_buffer_resource(kCdnaBufferBase, /*num_records=*/1u << 20,
                                                  /*stride=*/256,
                                                  kIndexStride16 | kGfx9AddTidEnable,
                                                  /*swizzle_enable=*/true));
    inst = cdna_mubuf_offen_inst(cdna4::kBufferLoadDwordMubuf);
    auto stride_256 = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
    EXPECT_EQ(stride_256.scratch_addr_stride, 64u) << arch;
    EXPECT_EQ(stride_256.per_lane_addr[15], kCdnaBufferBase + 60) << arch;
    EXPECT_EQ(stride_256.per_lane_addr[16], kCdnaBufferBase + 4096) << arch;
    EXPECT_EQ(stride_256.per_lane_addr[17], kCdnaBufferBase + 4100) << arch;
    EXPECT_EQ(stride_256.per_lane_addr[32], kCdnaBufferBase + 8192) << arch;
    // DATA_FORMAT 32 extends the swizzled STRIDE: 0 -> 65536, 256 -> 65792.
    for (auto [stride, stride18] : {std::pair{0u, 65536u}, {256u, 65792u}}) {
      wave.set_resource(encode_gfx9_buffer_resource(
          kCdnaBufferBase, /*num_records=*/1u << 20, stride,
          kIndexStride16 | kGfx9DataFormat32 | kGfx9AddTidEnable, /*swizzle_enable=*/true));
      auto dfmt_stride = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
      EXPECT_EQ(dfmt_stride.per_lane_addr[16], kCdnaBufferBase + 16 * stride18) << arch;
      EXPECT_EQ(dfmt_stride.per_lane_addr[17], kCdnaBufferBase + 16 * stride18 + 4) << arch;
      EXPECT_EQ(dfmt_stride.per_lane_addr[63], kCdnaBufferBase + 48 * stride18 + 60) << arch;
    }
  }
}

TEST(CdnaAddrCalcTest, NonAddTidSwizzleKeepsMultiDwordPayloadContiguous) {
  constexpr uint32_t kNonScratchWord3 = 0x00110000u; // Representative corpus V#; ADD_TID is clear.
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    CdnaBufferWave wave(arch);
    ASSERT_NE(wave.wf, nullptr) << arch;
    wave.set_resource(encode_gfx9_buffer_resource(kCdnaBufferBase, /*num_records=*/1u << 20,
                                                  /*stride=*/512, kNonScratchWord3,
                                                  /*swizzle_enable=*/true));
    wave.set_lanes(4, {4});

    auto dwordx4 =
        cdna_mubuf_addresses(cdna_mubuf_offen_inst(cdna4::kBufferLoadDwordx4Mubuf), *wave.wf, 4, 4);
    EXPECT_EQ(dwordx4.per_lane_addr[0], kCdnaBufferBase + 4) << arch;
    EXPECT_FALSE(dwordx4.scratch_swizzle) << arch;
    EXPECT_EQ(dwordx4.scratch_addr_stride, 0u) << arch;
  }
}

TEST(CdnaAddrCalcTest, BufferSwizzleTracksPostSwizzleBaseOffset) {
  constexpr uint32_t kScratchWord3 = 0x00EA4FACu;
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    CdnaBufferWave wave(arch);
    ASSERT_NE(wave.wf, nullptr) << arch;
    wave.set_resource(encode_gfx9_buffer_resource(kCdnaBufferBase, /*num_records=*/1u << 20,
                                                  /*stride=*/0, kScratchWord3,
                                                  /*swizzle_enable=*/true));
    wave.set_lanes(4, {0});
    cdna4::MubufMachineInst inst = cdna_mubuf_offen_inst(cdna4::kBufferLoadDwordMubuf);
    inst.soffset = CdnaBufferWave::kSoffset;
    for (uint32_t soffset : {1u, 2u, 3u}) {
      wave.set_soffset(soffset);
      amdgpu::VectorMemState swizzled = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
      EXPECT_EQ(swizzled.per_lane_addr[0], kCdnaBufferBase + soffset) << arch;
      EXPECT_EQ(swizzled.scratch_addr_base_offset, soffset) << arch;

      amdgpu::VectorMemState typed(amdgpu::GLOBAL_MEM);
      typed.elem_size = 4;
      typed.num_elems = 1;
      cdna4::MtbufMachineInst mtbuf =
          cdna_mtbuf_inst(cdna4::kTbufferLoadFormatXMtbuf, /*offen=*/true);
      mtbuf.soffset = CdnaBufferWave::kSoffset;
      amdgpu::addr_calc::mtbuf_calculate_addresses(mtbuf, *wave.wf, typed);
      EXPECT_EQ(typed.per_lane_addr[0], kCdnaBufferBase + soffset) << arch;
      EXPECT_EQ(typed.scratch_addr_base_offset, soffset) << arch;
    }
  }
}

TEST(CdnaAddrCalcTest, MubufSwizzleIgnoresUserVmBits) {
  constexpr std::array<uint32_t, 4> kLanes = {0, 1, 17, 63};
  // word3[20:19] is User VM Enable/Mode on GFX9, not ELEMENT_SIZE: addressing must not see it.
  constexpr uint32_t kScratchWord3 = 0x00EA4FACu;
  constexpr uint32_t kUserVmBits = 3u << 19;
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    for (uint32_t word3 : {kScratchWord3 & ~kUserVmBits, kScratchWord3 | kUserVmBits}) {
      CdnaBufferWave wave(arch);
      ASSERT_NE(wave.wf, nullptr) << arch << " word3 " << word3;
      wave.set_resource(encode_gfx9_buffer_resource(kCdnaBufferBase, /*num_records=*/1u << 20,
                                                    /*stride=*/0, word3,
                                                    /*swizzle_enable=*/true));
      auto inst = cdna_mubuf_offen_inst(cdna4::kBufferLoadDwordMubuf);
      for (auto [voffset, row] : {std::pair{0u, 0u}, {4u, 256u}}) {
        wave.set_all_lanes(4, voffset);
        auto swizzled = cdna_mubuf_addresses(inst, *wave.wf, 4, 1);
        EXPECT_EQ(swizzled.scratch_addr_stride, 256u) << arch << " word3 " << word3;
        for (uint32_t lane : kLanes) {
          EXPECT_EQ(swizzled.per_lane_addr[lane], kCdnaBufferBase + row + 4 * lane)
              << arch << " word3 " << word3 << " voffset " << voffset;
        }
      }
      // dwordx2 keeps the same per-element stride, so the element is still a dword.
      wave.set_all_lanes(4, 0);
      auto dwordx2 = cdna_mubuf_addresses(cdna_mubuf_offen_inst(cdna4::kBufferLoadDwordx2Mubuf),
                                          *wave.wf, 4, 2);
      EXPECT_EQ(dwordx2.scratch_addr_stride, 256u) << arch << " word3 " << word3;
      for (uint32_t lane : kLanes) {
        EXPECT_EQ(dwordx2.per_lane_addr[lane], kCdnaBufferBase + 4 * lane)
            << arch << " word3 " << word3;
      }
    }
  }
}

TEST(CdnaAddrCalcTest, MubufSubDwordExactEnd) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    CdnaBufferWave wave(arch);
    ASSERT_NE(wave.wf, nullptr) << arch;
    wave.set_resource(encode_gfx9_buffer_resource(kCdnaBufferBase, /*num_records=*/120));
    wave.set_lanes(4, {119, 120});
    auto ubyte_load =
        cdna_mubuf_addresses(cdna_mubuf_offen_inst(cdna4::kBufferLoadUbyteMubuf), *wave.wf, 1, 1);
    EXPECT_EQ(ubyte_load.lane_mask, 0x1ULL) << arch;
    wave.set_lanes(4, {118, 119});
    auto ushort_load =
        cdna_mubuf_addresses(cdna_mubuf_offen_inst(cdna4::kBufferLoadUshortMubuf), *wave.wf, 2, 1);
    EXPECT_EQ(ushort_load.lane_mask, 0x1ULL) << arch;
    wave.set_lanes(4, {116, 117});
    auto dword_load =
        cdna_mubuf_addresses(cdna_mubuf_offen_inst(cdna4::kBufferLoadDwordMubuf), *wave.wf, 4, 1);
    EXPECT_EQ(dword_load.lane_mask, 0x1ULL) << arch;
  }
}

void expect_vector_lane_reads_use_own_wave_vgprs(rocjitsu::IsaFamily arch) {
  amdgpu::GpuMemory mem("rdna_lane_read_mem");
  amdgpu::L2Cache l2("rdna_lane_read_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = arch;
  cfg.num_wf_slots = 4;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 256;
  cfg.lds_size_kb = 64;

  auto cu = amdgpu::ComputeUnitCore::create("rdna_lane_read_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);
  EXPECT_EQ(cu->vgpr_storage_lane_count(), arch == rocjitsu::IsaFamily::Cdna5 ? 32u : 64u);

  std::array<amdgpu::Wavefront *, 4> wfs{};
  for (uint32_t i = 0; i < wfs.size(); ++i) {
    wfs[i] = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
    ASSERT_NE(wfs[i], nullptr);
    const uint32_t vbase = wfs[i]->vgpr_alloc().base;
    cu->write_vgpr(vbase + 1, 0, 0x100u + i);
    cu->write_vgpr(vbase + 4, 0, 0xdead0000u + i);
    cu->write_vgpr(vbase + 4, 31, 0x300u + i);
    const uint32_t registers_per_lazy_chunk =
        4096u / (cu->vgpr_storage_lane_count() * sizeof(uint32_t));
    ASSERT_EQ((vbase + 159) % registers_per_lazy_chunk, registers_per_lazy_chunk - 1);
    cu->write_vgpr(vbase + 159, 0, 0xbeef0000u + i);
    cu->write_vgpr(vbase + 159, 2, 0x200u + i);
    cu->write_vgpr(vbase + 159, 11, 0x600u + i);
    cu->write_vgpr(vbase + 159, 31, 0x400u + i);
    cu->write_vgpr(vbase + 160, 11, 0xdead6000u + i);
  }

  auto decoder = Decoder::create(arch);
  ASSERT_NE(decoder, nullptr);

  constexpr std::array<uint32_t, 2> kReadfirstlaneS24V1 = {
      0x7e300501u, // v_readfirstlane_b32_e32 s24, v1
      0u,
  };
  constexpr std::array<uint32_t, 2> kReadlaneS4V159Lane2 = {
      0xd7600004u, // v_readlane_b32 s4, v159, 2
      0x0201059fu,
  };
  constexpr std::array<uint32_t, 2> kReadlaneS4V4Lane31 = {
      0xd7600004u, // v_readlane_b32 s4, v4, 31
      0x02013f04u,
  };
  constexpr std::array<uint32_t, 2> kReadlaneS4V159S2 = {
      0xd7600004u, // v_readlane_b32 s4, v159, s2
      0x0200059fu,
  };
  constexpr std::array<uint32_t, 2> kWritelaneV159S4S2 = {
      0xd761009fu, // v_writelane_b32 v159, s4, s2
      0x02000404u,
  };

  for (uint32_t i = 0; i < wfs.size(); ++i) {
    const uint32_t sbase = wfs[i]->sgpr_alloc().base;
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, kReadfirstlaneS24V1.data()));
    ASSERT_NE(inst, nullptr);
    cu->write_sgpr(sbase + 24, 0);
    EXPECT_TRUE(cu->execute_instruction(inst.get(), *wfs[i]).succeeded());
    EXPECT_EQ(cu->read_sgpr(sbase + 24), 0x100u + i);
  }

  for (uint32_t i = 0; i < wfs.size(); ++i) {
    const uint32_t sbase = wfs[i]->sgpr_alloc().base;
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, kReadlaneS4V159Lane2.data()));
    ASSERT_NE(inst, nullptr);
    cu->write_sgpr(sbase + 2, 0);
    cu->write_sgpr(sbase + 4, 0);
    EXPECT_TRUE(cu->execute_instruction(inst.get(), *wfs[i]).succeeded());
    EXPECT_EQ(cu->read_sgpr(sbase + 4), 0x200u + i);
  }

  for (uint32_t i = 0; i < wfs.size(); ++i) {
    const uint32_t sbase = wfs[i]->sgpr_alloc().base;
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, kReadlaneS4V4Lane31.data()));
    ASSERT_NE(inst, nullptr);
    cu->write_sgpr(sbase + 4, 0);
    cu->write_sgpr(sbase + 31, 0);
    EXPECT_TRUE(cu->execute_instruction(inst.get(), *wfs[i]).succeeded());
    EXPECT_EQ(cu->read_sgpr(sbase + 4), 0x300u + i);
  }

  for (uint32_t i = 0; i < wfs.size(); ++i) {
    const uint32_t sbase = wfs[i]->sgpr_alloc().base;
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, kReadlaneS4V159S2.data()));
    ASSERT_NE(inst, nullptr);
    cu->write_sgpr(sbase + 2, 31);
    cu->write_sgpr(sbase + 4, 0);
    EXPECT_TRUE(cu->execute_instruction(inst.get(), *wfs[i]).succeeded());
    EXPECT_EQ(cu->read_sgpr(sbase + 4), 0x400u + i);
  }

  for (uint32_t i = 0; i < wfs.size(); ++i) {
    const uint32_t sbase = wfs[i]->sgpr_alloc().base;
    const uint32_t vbase = wfs[i]->vgpr_alloc().base;
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, kWritelaneV159S4S2.data()));
    ASSERT_NE(inst, nullptr);
    cu->write_sgpr(sbase + 2, 31);
    cu->write_sgpr(sbase + 4, 0x500u + i);
    EXPECT_TRUE(cu->execute_instruction(inst.get(), *wfs[i]).succeeded());
    EXPECT_EQ(cu->read_vgpr(vbase + 159, 2), 0x200u + i);
    EXPECT_EQ(cu->read_vgpr(vbase + 159, 31), 0x500u + i);
  }

  // In Wave32, only selector bits [4:0] are used. Put the source VGPR at the
  // end of a lazy-storage chunk so an unnormalized selector would access the
  // next register instead of the selected lane in this register.
  for (uint32_t i = 0; i < wfs.size(); ++i) {
    ASSERT_EQ(wfs[i]->wf_size(), 32u);
    const uint32_t sbase = wfs[i]->sgpr_alloc().base;
    const uint32_t vbase = wfs[i]->vgpr_alloc().base;
    std::unique_ptr<Instruction> write_inst(decode_valid(*decoder, kWritelaneV159S4S2.data()));
    std::unique_ptr<Instruction> read_inst(decode_valid(*decoder, kReadlaneS4V159S2.data()));
    ASSERT_NE(write_inst, nullptr);
    ASSERT_NE(read_inst, nullptr);
    cu->write_sgpr(sbase + 2, 43);
    cu->write_sgpr(sbase + 4, 0x700u + i);
    EXPECT_TRUE(cu->execute_instruction(write_inst.get(), *wfs[i]).succeeded());
    EXPECT_EQ(cu->read_vgpr(vbase + 159, 11), 0x700u + i);
    EXPECT_EQ(cu->read_vgpr(vbase + 159, 31), 0x500u + i);
    EXPECT_EQ(cu->read_vgpr(vbase + 160, 11), 0xdead6000u + i);

    cu->write_sgpr(sbase + 4, 0);
    EXPECT_TRUE(cu->execute_instruction(read_inst.get(), *wfs[i]).succeeded());
    EXPECT_EQ(cu->read_sgpr(sbase + 4), 0x700u + i);
  }
}

TEST(RdnaVectorLaneReadTest, Wave64SelectorsShareOneArchitecturalRegisterContext) {
  amdgpu::GpuMemory mem("rdna_wave64_lane_read_mem");
  amdgpu::L2Cache l2("rdna_wave64_lane_read_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 256;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("rdna_wave64_lane_read_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf, 64);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 64u);
  EXPECT_EQ(cu->num_wfs(), 1u);

  constexpr std::array<uint32_t, 2> kReadlaneS4V159S2 = {
      0xd7600004u, // v_readlane_b32 s4, v159, s2
      0x0200059fu,
  };
  constexpr std::array<uint32_t, 2> kWritelaneV159S4S2 = {
      0xd761009fu, // v_writelane_b32 v159, s4, s2
      0x02000404u,
  };
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> read_inst(decode_valid(*decoder, kReadlaneS4V159S2.data()));
  std::unique_ptr<Instruction> write_inst(decode_valid(*decoder, kWritelaneV159S4S2.data()));
  ASSERT_NE(read_inst, nullptr);
  ASSERT_NE(write_inst, nullptr);

  const uint32_t sbase = wf->sgpr_alloc().base;
  const uint32_t vbase = wf->vgpr_alloc().base;
  cu->write_vgpr(vbase + 159, 11, 0x11111111u);
  cu->write_vgpr(vbase + 159, 43, 0x43434343u);
  cu->write_vgpr(vbase + 160, 11, 0xdeadbeefu);
  cu->write_sgpr(sbase + 2, 43);
  EXPECT_TRUE(cu->execute_instruction(read_inst.get(), *wf).succeeded());
  EXPECT_EQ(cu->read_sgpr(sbase + 4), 0x43434343u);

  cu->write_sgpr(sbase + 4, 0x84848484u);
  EXPECT_TRUE(cu->execute_instruction(write_inst.get(), *wf).succeeded());
  EXPECT_EQ(cu->read_vgpr(vbase + 159, 43), 0x84848484u);
  EXPECT_EQ(cu->read_vgpr(vbase + 159, 11), 0x11111111u);
  EXPECT_EQ(cu->read_vgpr(vbase + 160, 11), 0xdeadbeefu);
}

TEST(CdnaVectorLaneReadTest, Wave64ScalarLaneSelectorsReachUpperHalf) {
  ScopedIsaExecutionBackend execution_backend_scope{&cdna4::execution_backend()};
  amdgpu::GpuMemory mem("cdna_wave64_lane_read_mem");
  amdgpu::L2Cache l2("cdna_wave64_lane_read_l2");
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Cdna4;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 128;
  cfg.vgprs_per_wf = 256;
  cfg.lds_size_kb = 64;
  auto cu = amdgpu::ComputeUnitCore::create("cdna_wave64_lane_read_cu", cfg, &mem, &l2);
  ASSERT_NE(cu, nullptr);

  auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 64u);

  constexpr uint32_t kVgpr = 159;
  constexpr uint32_t kLane = 43;
  constexpr uint32_t kValue = 0x43434343u;
  const uint32_t sbase = wf->sgpr_alloc().base;
  const uint32_t vbase = wf->vgpr_alloc().base;

  cdna4::Vop3MachineInst read_raw{};
  read_raw.vdst = 4;
  read_raw.src0 = 256u + kVgpr;
  read_raw.src1 = 2;
  cdna4::VReadlaneB32Vop3 read_inst(reinterpret_cast<const cdna4::MachineInst *>(&read_raw));

  cdna4::Vop3MachineInst write_raw{};
  write_raw.vdst = kVgpr;
  write_raw.src0 = 4;
  write_raw.src1 = 2;
  cdna4::VWritelaneB32Vop3 write_inst(reinterpret_cast<const cdna4::MachineInst *>(&write_raw));

  cu->write_vgpr(vbase + kVgpr, 11, 0x11111111u);
  cu->write_vgpr(vbase + kVgpr, kLane, kValue);
  cu->write_sgpr(sbase + 2, kLane);
  read_inst.execute_impl(*wf);
  EXPECT_EQ(cu->read_sgpr(sbase + 4), kValue);

  cu->write_sgpr(sbase + 4, 0x84848484u);
  write_inst.execute_impl(*wf);
  EXPECT_EQ(cu->read_vgpr(vbase + kVgpr, kLane), 0x84848484u);
  EXPECT_EQ(cu->read_vgpr(vbase + kVgpr, 11), 0x11111111u);
}

TEST(RdnaVectorLaneReadTest, ReadlaneFamilyUsesDecodedSourceVgprPerWave) {
  {
    SCOPED_TRACE("rdna3");
    expect_vector_lane_reads_use_own_wave_vgprs(rocjitsu::IsaFamily::Rdna3);
  }
  {
    SCOPED_TRACE("rdna4");
    expect_vector_lane_reads_use_own_wave_vgprs(rocjitsu::IsaFamily::Rdna4);
  }
  {
    SCOPED_TRACE("gfx1250");
    ScopedIsaExecutionBackend execution_backend_scope{&cdna5::execution_backend()};
    expect_vector_lane_reads_use_own_wave_vgprs(rocjitsu::IsaFamily::Cdna5);
  }
}

TEST(Rdna4GlobalLoadTransposeTest, Wave64B128ReadsLowHalfAndWritesTwoVgprs) {
  amdgpu::VectorMemState state(amdgpu::GLOBAL_MEM);
  state.wf_size = 64;
  state.lane_mask = ~0ULL;
  state.elem_size = 4;
  state.num_elems = 4;
  state.transpose = static_cast<uint8_t>(amdgpu::TransposeKind::TR16_B128);
  state.response_data.resize(64 * 16, 0xEE);
  for (uint32_t lane = 0; lane < 32; ++lane) {
    for (uint32_t halfword = 0; halfword < 8; ++halfword) {
      const uint16_t value = static_cast<uint16_t>((lane << 8) | halfword);
      std::memcpy(&state.response_data[lane * 16 + halfword * 2], &value, sizeof(value));
    }
  }

  EXPECT_EQ(amdgpu::transpose_request_lane_mask(state, state.wf_size), 0xFFFFFFFFULL);
  amdgpu::transpose_response(state);

  ASSERT_EQ(state.num_elems, 2u);
  ASSERT_EQ(state.response_data.size(), 64u * sizeof(uint64_t));
  auto result = [&](uint32_t lane) {
    uint64_t value = 0;
    std::memcpy(&value, &state.response_data[lane * sizeof(value)], sizeof(value));
    return value;
  };
  EXPECT_EQ(result(0), 0x0300020001000000ULL);
  EXPECT_EQ(result(32), 0x0700060005000400ULL);
  EXPECT_EQ(result(63), 0x1F071E071D071C07ULL);
}
} // namespace
