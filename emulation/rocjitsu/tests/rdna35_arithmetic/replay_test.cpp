// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Replay the gfx1151 instruction corpus through the decoder and compute unit.

#include "compute_unit_test_util.h"
#include "gfx1151_cases.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/vm/amdgpu/cu/memory_pipeline.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <cstring>
#include <gtest/gtest.h>
#include <string>

namespace {
using namespace rdna35_capture;
namespace amdgpu = rocjitsu::amdgpu;
using amdgpu::ArithmeticSemantics;

uint64_t pair(const uint32_t *p) { return (uint64_t(p[1]) << 32) | p[0]; }

void load(amdgpu::ComputeUnitCore &cu, amdgpu::Wavefront &wave, unsigned width,
          std::span<const uint32_t> input) {
  const unsigned sb = wave.sgpr_alloc().base;
  for (unsigned r = 0; r < 8; ++r)
    cu.write_sgpr(sb + 16 + r, input[r]);
  wave.set_exec_raw(pair(input.data() + 8));
  wave.set_vcc_raw(pair(input.data() + 10));
  wave.set_mode_raw(input[12]);
  wave.set_trapsts(input[13]);
  wave.write_scc(input[14]);
  wave.set_m0(input[15]);
  if (input.size() == kScalarWords)
    return;
  for (unsigned r = 0; r < 4; ++r)
    cu.write_sgpr(sb + 32 + r, input[kScalarWords + 31 * width + r]);
  for (unsigned r = 0; r < kInputVgprs; ++r)
    std::memcpy(cu.raw_vgpr_data(wave.vgpr_alloc().base + r),
                input.data() + kScalarWords + r * width, width * sizeof(uint32_t));
}

void read(amdgpu::ComputeUnitCore &cu, amdgpu::Wavefront &wave, unsigned width,
          std::span<uint32_t> state) {
  for (unsigned r = 0; r < 8; ++r)
    state[r] = cu.read_sgpr(wave.sgpr_alloc().base + 16 + r);
  state[8] = uint32_t(wave.exec_raw());
  state[9] = uint32_t(wave.exec_raw() >> 32);
  state[10] = uint32_t(wave.vcc());
  state[11] = uint32_t(wave.vcc() >> 32);
  state[12] = wave.mode_raw() & kModeMask;
  state[13] = wave.trapsts();
  state[14] = wave.read_scc();
  state[15] = wave.m0();
  if (state.size() == kScalarWords)
    return;
  for (unsigned r = 0; r < kOutputVgprs; ++r)
    std::memcpy(state.data() + kScalarWords + r * width,
                cu.raw_vgpr_data(wave.vgpr_alloc().base + r), width * sizeof(uint32_t));
}

void replay(unsigned width, ArithmeticSemantics semantics) {
  amdgpu::GpuMemory memory("rdna35");
  amdgpu::L2Cache l2("rdna35");
  l2.set_backing_memory(&memory);
  const auto data = nodes();
  for (unsigned i = 0; i < data.size(); ++i)
    memory.write32(kResourceBase + i * 4, data[i]);
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = rocjitsu::IsaFamily::Rdna3_5;
  cfg.arithmetic.semantics = semantics;
  cfg.num_wf_slots = 1;
  cfg.sgprs_per_wf = 104;
  cfg.vgprs_per_wf = kInputVgprs;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(rocjitsu::test::initialize_compute_unit(cu, "rdna35", cfg, &memory, &l2));
  auto *wave = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf, width);
  ASSERT_NE(wave, nullptr);
  auto decoder = rocjitsu::Decoder::create(cfg.arch);
  amdgpu::GlobalMemPipeline pipeline(&cu->l1_vector(), &l2);
  Inputs inputs(width);
  // A failed form should stop this mnemonic without hiding failures in later ones.
  auto check_instruction = [&](const Instruction &ins) {
    SCOPED_TRACE(ins.name);
    auto &batch = inputs.batch(ins);
    Digest actual;
    std::vector<uint32_t> state(batch.out);
    unsigned index = 0;
    for (const Form &form : ins.forms) {
      SCOPED_TRACE(index++);
      if (&batch == &inputs.image)
        batch.setup_image(width, ins, form);
      actual.add(form);
      auto decoded = decoder->decode_window(form.encoding());
      ASSERT_TRUE(decoded.succeeded());
      ASSERT_EQ(decoded.value()->size(), static_cast<int>(form.encoding().size_bytes()));
      auto mnemonic = decoded.value()->mnemonic();
      if (ins.name.starts_with("V_DUAL_")) {
        constexpr std::string_view left = "v_dual_mov_b32 :: ", right = " :: v_dual_mov_b32";
        if (mnemonic.starts_with(left)) {
          mnemonic.remove_prefix(left.size());
        } else {
          ASSERT_TRUE(mnemonic.ends_with(right));
          mnemonic.remove_suffix(right.size());
        }
      }
      if (mnemonic.ends_with("_e32") || mnemonic.ends_with("_e64"))
        mnemonic.remove_suffix(4);
      ASSERT_STRCASEEQ(std::string(mnemonic).c_str(), ins.name.data());
      for (unsigned sample = 0; sample < batch.count; ++sample) {
        const auto input = std::span(batch.inputs).subspan(batch.in * sample, batch.in);
        load(*cu, *wave, width, input);
        if (ins.name.starts_with("IMAGE_BVH")) {
          // The pipeline owns the instruction until the node fetch completes.
          auto ray = decoder->decode_window(form.encoding());
          ASSERT_TRUE(ray.succeeded());
          ASSERT_TRUE(cu->execute_instruction(ray.value().get(), *wave).succeeded()) << sample;
          ASSERT_EQ(pipeline.issue(ray.value().release(), *wave),
                    amdgpu::VmAccessOutcome::Complete);
          ASSERT_FALSE(wave->instruction_execution_failed()) << sample;
        } else {
          ASSERT_TRUE(cu->execute_instruction(decoded.value().get(), *wave).succeeded()) << sample;
        }
        read(*cu, *wave, width, state);
        if (semantics != ArithmeticSemantics::BitExactStrictWithFpStatus) {
          ASSERT_EQ(state[13], input[13]) << sample;
        }
        actual.add(state);
      }
    }
    const auto &expected = ins.expected[width == 64];
    EXPECT_EQ(actual.registers, expected.registers);
    if (semantics == ArithmeticSemantics::BitExactStrictWithFpStatus) {
      EXPECT_EQ(actual.trapsts, expected.trapsts);
    }
  };
  static_assert(std::size(kInstructions) == 713);
  size_t form_count = 0;
  std::string_view previous;
  for (const auto &ins : kInstructions) {
    EXPECT_LT(previous, ins.name);
    previous = ins.name;
    if (width == 64 && ins.name.starts_with("V_DUAL_"))
      continue;
    form_count += ins.forms.size();
    wave->clear_instruction_execution_error();
    check_instruction(ins);
  }
  EXPECT_EQ(form_count, width == 32 ? 4478u : 4416u);
  wave->halt();
}

TEST(Rdna35Arithmetic, Wave32BestEffort) { replay(32, ArithmeticSemantics::BitExactBestEffort); }
TEST(Rdna35Arithmetic, Wave64BestEffort) { replay(64, ArithmeticSemantics::BitExactBestEffort); }
TEST(Rdna35Arithmetic, Wave32Strict) { replay(32, ArithmeticSemantics::BitExactStrict); }
TEST(Rdna35Arithmetic, Wave64Strict) { replay(64, ArithmeticSemantics::BitExactStrict); }
TEST(Rdna35Arithmetic, Wave32StrictWithStatus) {
  replay(32, ArithmeticSemantics::BitExactStrictWithFpStatus);
}
TEST(Rdna35Arithmetic, Wave64StrictWithStatus) {
  replay(64, ArithmeticSemantics::BitExactStrictWithFpStatus);
}
} // namespace
