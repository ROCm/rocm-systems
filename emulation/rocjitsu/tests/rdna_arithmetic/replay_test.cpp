// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Replay the RDNA arithmetic captures through the decoder and compute unit.

#include "compute_unit_test_util.h"
#include "gfx10_cases.h"
#include "gfx1201_cases.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/vm/amdgpu/cu/memory_pipeline.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <cstring>
#include <gtest/gtest.h>
#include <map>
#include <string>

namespace {
using namespace rdna_capture;
using rocjitsu::IsaFamily;
namespace amdgpu = rocjitsu::amdgpu;
using amdgpu::ArithmeticSemantics;

uint64_t pair(const uint32_t *p) { return (uint64_t(p[1]) << 32) | p[0]; }

void load(amdgpu::ComputeUnitCore &cu, amdgpu::Wavefront &wave, unsigned width,
          std::span<const uint32_t> input) {
  const unsigned sb = wave.sgpr_alloc().base;
  for (unsigned r = 0; r < 8; ++r) {
    cu.write_sgpr(sb + 16 + r, input[r]);
  }
  wave.set_exec_raw(pair(input.data() + 8));
  wave.set_vcc_raw(pair(input.data() + 10));
  wave.set_mode_raw(input[12]);
  wave.set_trapsts(input[13]);
  wave.write_scc(input[14]);
  wave.set_m0(input[15]);
  if (input.size() == kScalarWords) {
    return;
  }
  for (unsigned r = 0; r < 4; ++r) {
    cu.write_sgpr(sb + 32 + r, input[kScalarWords + 31 * width + r]);
  }
  for (unsigned r = 0; r < kInputVgprs; ++r) {
    std::memcpy(cu.raw_vgpr_data(wave.vgpr_alloc().base + r),
                input.data() + kScalarWords + r * width, width * sizeof(uint32_t));
  }
}

void read(amdgpu::ComputeUnitCore &cu, amdgpu::Wavefront &wave, unsigned width,
          std::span<uint32_t> state) {
  for (unsigned r = 0; r < 8; ++r) {
    state[r] = cu.read_sgpr(wave.sgpr_alloc().base + 16 + r);
  }
  state[8] = uint32_t(wave.exec_raw());
  state[9] = uint32_t(wave.exec_raw() >> 32);
  state[10] = uint32_t(wave.vcc());
  state[11] = uint32_t(wave.vcc() >> 32);
  state[12] = wave.mode_raw() & kModeMask;
  state[13] = wave.trapsts();
  state[14] = wave.read_scc();
  state[15] = wave.m0();
  if (state.size() == kScalarWords) {
    return;
  }
  for (unsigned r = 0; r < kOutputVgprs; ++r) {
    std::memcpy(state.data() + kScalarWords + r * width,
                cu.raw_vgpr_data(wave.vgpr_alloc().base + r), width * sizeof(uint32_t));
  }
}

struct Capture {
  IsaFamily arch;
  const char *name;
  unsigned instructions, forms32, forms64;
};

constexpr Capture kGfx1010Capture{IsaFamily::Rdna1, "Gfx1010", 607, 3361, 3361};
constexpr Capture kGfx1030Capture{IsaFamily::Rdna2, "Gfx1030", 614, 3411, 3411};
constexpr Capture kGfx1100Capture{IsaFamily::Rdna3, "Gfx1100", 655, 4276, 4214};
constexpr Capture kGfx1151Capture{IsaFamily::Rdna3_5, "Gfx1151", 713, 4478, 4416};
constexpr Capture kGfx1201Capture{IsaFamily::Rdna4, "Gfx1201", 735, 4498, 4436};

using Inventory = std::map<std::string_view, Instruction>;

void inventory(const Capture &target, Inventory &entries) {
  auto append = [&](std::span<const Instruction> table) {
    std::string_view previous;
    for (const auto &ins : table) {
      ASSERT_LT(previous, ins.name);
      previous = ins.name;
      // The only gfx1100 omissions from the gfx1151 table are 58 scalar FP operations.
      if (target.arch == IsaFamily::Rdna3 && ins.name.starts_with("S_") &&
          (ins.name.find("F16") != ins.name.npos || ins.name.find("F32") != ins.name.npos)) {
        continue;
      }
      ASSERT_TRUE(entries.emplace(ins.name, ins).second) << ins.name;
    }
  };
  if (target.arch == IsaFamily::Rdna1 || target.arch == IsaFamily::Rdna2) {
    append(kGfx10Common);
    if (target.arch == IsaFamily::Rdna1) {
      append(kGfx1010);
    } else {
      append(kGfx1030);
    }
  } else {
    append(kGfx1151);
  }
  if (target.arch == IsaFamily::Rdna4) {
    for (auto name : kAbsentOnGfx1201) {
      ASSERT_EQ(entries.erase(name), 1u) << name;
    }
    std::string_view previous;
    for (const auto &ins : kGfx1201Changes) {
      ASSERT_LT(previous, ins.name);
      previous = ins.name;
      if (ins.forms.size()) {
        entries.insert_or_assign(ins.name, ins);
      } else {
        auto it = entries.find(ins.name);
        ASSERT_NE(it, entries.end()) << ins.name;
        it->second.expected[0] = ins.expected[0];
        it->second.expected[1] = ins.expected[1];
      }
    }
  }
  ASSERT_EQ(entries.size(), target.instructions);
}

void replay(const Capture &target, unsigned width, ArithmeticSemantics semantics) {
  SCOPED_TRACE(target.name);
  Inventory entries;
  ASSERT_NO_FATAL_FAILURE(inventory(target, entries));
  amdgpu::GpuMemory memory("rdna");
  amdgpu::L2Cache l2("rdna");
  l2.set_backing_memory(&memory);
  const auto data = nodes();
  for (unsigned i = 0; i < data.size(); ++i) {
    memory.write32(kResourceBase + i * 4, data[i]);
  }
  amdgpu::ComputeUnitCore::Config cfg{};
  cfg.arch = target.arch;
  cfg.arithmetic.semantics = semantics;
  cfg.num_wf_slots = 1;
  cfg.lds_size_kb = 1;
  cfg.sgprs_per_wf = 104;
  cfg.vgprs_per_wf = kInputVgprs;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  ASSERT_NO_FATAL_FAILURE(rocjitsu::test::initialize_compute_unit(cu, "rdna", cfg, &memory, &l2));
  auto *wave = cu->dispatch_wf(0, 0, cfg.sgprs_per_wf, cfg.vgprs_per_wf, width);
  ASSERT_NE(wave, nullptr);
  auto decoder = rocjitsu::Decoder::create(cfg.arch);
  amdgpu::GlobalMemPipeline pipeline(&cu->l1_vector(), &l2);
  const bool gfx10 = cfg.arch == IsaFamily::Rdna1 || cfg.arch == IsaFamily::Rdna2;
  if (gfx10) {
    wave->set_lds_base(cu->allocate_lds(256));
    wave->set_lds_size(256);
  }
  const bool gfx12 = cfg.arch == IsaFamily::Rdna4;
  const auto graphics = gfx10   ? GraphicsIsa::Gfx10
                        : gfx12 ? GraphicsIsa::Gfx12
                                : GraphicsIsa::Gfx11;
  Inputs inputs(width, gfx12);
  // A failed form should stop this mnemonic without hiding failures in later ones.
  auto check_instruction = [&](const Instruction &ins) {
    SCOPED_TRACE(ins.name);
    auto &batch = inputs.batch(ins);
    Digest actual;
    std::vector<uint32_t> state(batch.out);
    unsigned index = 0;
    for (const Form &form : ins.forms) {
      SCOPED_TRACE(index++);
      if (&batch == &inputs.image) {
        batch.setup_image(width, graphics, ins, form);
      }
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
      if (mnemonic.ends_with("_sdwa")) {
        mnemonic.remove_suffix(5);
      }
      if (mnemonic.ends_with("_e32") || mnemonic.ends_with("_e64")) {
        mnemonic.remove_suffix(4);
      }
      ASSERT_STRCASEEQ(std::string(mnemonic).c_str(), ins.name.data());
      for (unsigned sample = 0; sample < batch.count; ++sample) {
        const auto input = std::span(batch.inputs).subspan(batch.in * sample, batch.in);
        load(*cu, *wave, width, input);
        if (gfx10 && ins.name.starts_with("V_INTERP_")) {
          // The capture initializes one LDS word per lane before the EXEC mask
          // takes effect. M0 selects attribute zero and one primitive per wave.
          wave->set_m0(0);
          for (unsigned lane = 0; lane < width; ++lane) {
            cu->lds().write32(wave->lds_base() + 4 * lane, input[kScalarWords + 30 * width + lane]);
          }
        }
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
        if (gfx12) {
          // Check the native MODE first. Restoring only the omitted stimulus
          // bits for hashing lets identical captures share their digest.
          ASSERT_EQ(state[12], input[12]) << sample;
          state[12] |= mode(sample) & kGfx11OnlyMode;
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
  size_t form_count = 0;
  for (const auto &[name, ins] : entries) {
    if (width == 64 && name.starts_with("V_DUAL_")) {
      continue;
    }
    form_count += ins.forms.size();
    wave->clear_instruction_execution_error();
    check_instruction(ins);
  }
  EXPECT_EQ(form_count, width == 32 ? target.forms32 : target.forms64);
  wave->halt();
}

class RdnaArithmetic : public testing::TestWithParam<Capture> {};

INSTANTIATE_TEST_SUITE_P(Hardware, RdnaArithmetic,
                         testing::Values(kGfx1010Capture, kGfx1030Capture, kGfx1100Capture,
                                         kGfx1151Capture, kGfx1201Capture),
                         [](const testing::TestParamInfo<Capture> &info) {
                           return info.param.name;
                         });

TEST_P(RdnaArithmetic, Wave32BestEffort) {
  replay(GetParam(), 32, ArithmeticSemantics::BitExactBestEffort);
}
TEST_P(RdnaArithmetic, Wave64BestEffort) {
  replay(GetParam(), 64, ArithmeticSemantics::BitExactBestEffort);
}
TEST_P(RdnaArithmetic, Wave32Strict) {
  replay(GetParam(), 32, ArithmeticSemantics::BitExactStrict);
}
TEST_P(RdnaArithmetic, Wave64Strict) {
  replay(GetParam(), 64, ArithmeticSemantics::BitExactStrict);
}
TEST_P(RdnaArithmetic, Wave32StrictWithStatus) {
  replay(GetParam(), 32, ArithmeticSemantics::BitExactStrictWithFpStatus);
}
TEST_P(RdnaArithmetic, Wave64StrictWithStatus) {
  replay(GetParam(), 64, ArithmeticSemantics::BitExactStrictWithFpStatus);
}
} // namespace
