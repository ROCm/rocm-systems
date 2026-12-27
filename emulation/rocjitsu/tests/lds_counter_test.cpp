// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/isa_traits.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/memory_pipeline.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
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

class LdsCounterTest : public ::testing::TestWithParam<rocjitsu::IsaFamily> {
protected:
  bool gfx9() const {
    const auto arch = GetParam();
    return arch == rocjitsu::IsaFamily::Cdna1 || arch == rocjitsu::IsaFamily::Cdna2 ||
           arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4;
  }
};

INSTANTIATE_TEST_SUITE_P(AllArchitectures, LdsCounterTest,
                         ::testing::Values(rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2,
                                           rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                                           rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna1,
                                           rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna3,
                                           rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Cdna5));

TEST_P(LdsCounterTest, AppendAndConsumeBroadcastOldCounterToSparseActiveLanes) {
  for (auto arch : {GetParam()}) {
    amdgpu::GpuMemory mem("lds_counter_mem");
    amdgpu::L2Cache l2("lds_counter_l2");
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = gfx9() ? 102 : 106;
    cfg.vgprs_per_wf = 16;
    cfg.lds_size_kb = 64;
    std::unique_ptr<amdgpu::ComputeUnitCore> cu;
    ASSERT_NO_FATAL_FAILURE(
        rocjitsu::test::initialize_compute_unit(cu, "lds_counter", cfg, &mem, &l2));
    auto decoder = Decoder::create(arch);
    auto *wf = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, 16);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(0x25);
    wf->set_lds_size(512);
    // RDNA ignores M0 for LDS counters. Use distinct values at the
    // instruction offset and at the address that would include M0.
    const bool rdna = arch_is_rdna(arch);
    wf->set_m0(rdna ? 64 : 0);
    const uint32_t offset = rdna ? 12 : 0;
    for (uint16_t op : {uint16_t{61}, uint16_t{62}}) {
      wf->lds().write32(offset, 99);
      wf->lds().write32(offset + 64, 17);
      for (uint32_t lane = 0; lane < 6; ++lane) {
        cu->write_vgpr(wf->vgpr_alloc().base + 6, lane, 0xdeadbeef);
      }
      // LLVM encoding: GFX9 uses op 189/190; RDNA and CDNA5 use 61/62.
      const std::array<uint32_t, 2> words{
          0xd8000000u | ((op + (gfx9() ? 128u : 0u)) << (gfx9() ? 17 : 18)) | offset, 6u << 24};
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
      ASSERT_NE(inst, nullptr);
      ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
      ASSERT_NE(inst->data(), nullptr);
      amdgpu::LocalMemPipeline pipeline;
      pipeline.issue(inst.release(), *wf);
      EXPECT_EQ(wf->lds().read32(offset), op == 61 ? 96u : 102u);
      EXPECT_EQ(wf->lds().read32(offset + 64), 17u);
      for (uint32_t lane = 0; lane < 6; ++lane) {
        EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base + 6, lane),
                  (0x25 & (1u << lane)) ? 99u : 0xdeadbeefu);
      }
    }
    wf->halt();
  }
}

} // namespace
