// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Decoded VOP3 FMAC execution with guest operands and execution masks.

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/generated/shared/execute_shared.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <array>
#include <cstdint>
#include <gtest/gtest.h>
#include <memory>
#include <string>

namespace {
using namespace rocjitsu;

constexpr uint32_t WF_SIZE = 64;
constexpr uint32_t SGPRS_PER_WF = 106;
constexpr uint32_t VGPRS_PER_WF = 256;
constexpr uint32_t kAccVgpr = 4; // accumulator (vdst)

constexpr void vop3_encode(uint32_t op, uint32_t vdst, uint32_t src0, uint32_t src1, uint32_t abs,
                           uint32_t neg, uint32_t omod, uint32_t clamp, uint32_t words[2]) {
  words[0] = (vdst & 0xFF) | ((abs & 0x7) << 8) | ((clamp & 0x1) << 15) | ((op & 0x3FF) << 16) |
             (0x34u << 26);
  words[1] = (src0 & 0x1FF) | ((src1 & 0x1FF) << 9) | ((omod & 0x3) << 27) | ((neg & 0x7) << 29);
}

enum class Kind { F32, F16, F64 };

struct Case {
  const char *name;
  uint32_t opcode;
  Kind kind;
};

const std::array<Case, 2> kCases = {{
    {"v_fmac_f32_vop3", 315, Kind::F32},
    {"v_fmac_f64_vop3", 260, Kind::F64},
}};

const std::array<uint32_t, 16> kF32 = {{
    0x3F800000u,
    0xBF800000u,
    0x40000000u,
    0xC0000000u,
    0x3FC00000u,
    0xBFC00000u,
    0x40400000u,
    0x40800000u,
    0x3F000000u,
    0xBF000000u,
    0x3E800000u,
    0xC0900000u,
    0x40000000u,
    0x40C00000u,
    0x41000000u,
    0xC1000000u,
}};
const std::array<uint32_t, 16> kF16 = {{
    0xDEAD3C00u,
    0xDEADBC00u,
    0xDEAD4000u,
    0xDEADC000u,
    0xDEAD4200u,
    0xDEADC200u,
    0xDEAD4400u,
    0xDEAD4500u,
    0xDEAD3800u,
    0xDEADB800u,
    0xDEAD3400u,
    0xDEADC480u,
    0xDEAD4000u,
    0xDEAD4600u,
    0xDEAD4800u,
    0xDEADC800u,
}};
const std::array<uint64_t, 16> kF64 = {{
    0x3FF0000000000000ull,
    0xBFF0000000000000ull,
    0x4000000000000000ull,
    0xC000000000000000ull,
    0x3FF8000000000000ull,
    0xBFF8000000000000ull,
    0x4008000000000000ull,
    0x4010000000000000ull,
    0x3FE0000000000000ull,
    0xBFE0000000000000ull,
    0x3FD0000000000000ull,
    0xC012000000000000ull,
    0x4000000000000000ull,
    0x4018000000000000ull,
    0x4020000000000000ull,
    0xC020000000000000ull,
}};

struct Fixture {
  amdgpu::GpuMemory gpu_mem;
  amdgpu::L2Cache l2;
  std::unique_ptr<amdgpu::ComputeUnitCore> cu;
  std::unique_ptr<Decoder> decoder;
  amdgpu::Wavefront *wf = nullptr;

  Fixture() : gpu_mem("vop3_fmac_mem"), l2("vop3_fmac_l2") {
    amdgpu::ComputeUnitCore::Config cfg{};
    cfg.arch = rocjitsu::IsaFamily::Cdna4;
    cfg.num_wf_slots = 1;
    cfg.sgprs_per_wf = SGPRS_PER_WF;
    cfg.vgprs_per_wf = VGPRS_PER_WF;
    cfg.lds_size_kb = 64;
    rocjitsu::test::initialize_compute_unit(cu, "cu_vop3_fmac", cfg, &gpu_mem, &l2);
    if (!cu) {
      return;
    }
    decoder = Decoder::create(rocjitsu::IsaFamily::Cdna4);
    wf = cu->dispatch_wf(0, 0, SGPRS_PER_WF, VGPRS_PER_WF);
  }

  void write64(uint32_t reg, uint32_t lane, uint64_t v) {
    cu->write_vgpr(reg, lane, static_cast<uint32_t>(v));
    cu->write_vgpr(reg + 1, lane, static_cast<uint32_t>(v >> 32));
  }

  void seed_inputs(Kind k, uint32_t rot, uint64_t exec) {
    uint32_t vb = wf->vgpr_alloc().base;
    for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
      if (k == Kind::F64) {
        write64(vb + 0, lane, kF64[lane % kF64.size()]);
        write64(vb + 2, lane, kF64[(lane + rot) % kF64.size()]);
        // Accumulator: distinct value (used as 3rd FMA arg + overwritten).
        write64(vb + kAccVgpr, lane, kF64[(lane + 2 * rot) % kF64.size()]);
      } else {
        const auto &v = (k == Kind::F32) ? kF32 : kF16;
        cu->write_vgpr(vb + 0, lane, v[lane % v.size()]);
        cu->write_vgpr(vb + 1, lane, v[(lane + rot) % v.size()]);
        cu->write_vgpr(vb + kAccVgpr, lane, v[(lane + 2 * rot) % v.size()]);
      }
    }
    wf->set_exec(exec);
  }

  std::array<uint64_t, WF_SIZE> run(Instruction *inst, Kind k, uint32_t rot, uint64_t exec) {
    seed_inputs(k, rot, exec);
    EXPECT_TRUE(cu->execute_instruction(inst, *wf).succeeded());
    std::array<uint64_t, WF_SIZE> out{};
    uint32_t vb = wf->vgpr_alloc().base;
    for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
      if (k == Kind::F64) {
        out[lane] = static_cast<uint64_t>(cu->read_vgpr(vb + kAccVgpr + 1, lane)) << 32 |
                    cu->read_vgpr(vb + kAccVgpr, lane);
      } else {
        out[lane] = cu->read_vgpr(vb + kAccVgpr, lane);
      }
    }
    return out;
  }
};

void check_case(const Case &c, uint32_t abs, uint32_t neg, uint32_t omod, uint32_t clamp,
                uint64_t exec) {
  // Runs one (case, mods, rot) in the requested execute mode (fresh Fixture +
  // decode per run isolates VGPR state).
  auto execute = [&](uint32_t rot) -> std::array<uint64_t, WF_SIZE> {
    Fixture fx;
    if (::testing::Test::HasFatalFailure()) {
      return {};
    }
    EXPECT_NE(fx.cu, nullptr);
    EXPECT_NE(fx.wf, nullptr);
    const uint32_t src1_v = (c.kind == Kind::F64) ? 2u : 1u;
    uint32_t words[4] = {0u, 0u, 0u, 0u};
    vop3_encode(c.opcode, /*vdst=*/kAccVgpr, /*src0=*/256, /*src1=*/256 + src1_v, abs, neg, omod,
                clamp, words);
    Instruction *inst = decode_valid(*fx.decoder, words);
    EXPECT_NE(inst, nullptr) << c.name << " decode failed";
    auto out = fx.run(inst, c.kind, rot, exec);
    delete inst;
    return out;
  };

  const std::size_t rot_max = (c.kind == Kind::F64) ? kF64.size() : kF32.size();
  for (uint32_t rot = 0; rot < rot_max; ++rot) {
    const auto result = execute(rot);
    for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
      if (!(exec & (uint64_t{1} << lane))) {
        EXPECT_EQ(result[lane], c.kind == Kind::F64   ? kF64[(lane + 2 * rot) % kF64.size()]
                                : c.kind == Kind::F32 ? kF32[(lane + 2 * rot) % kF32.size()]
                                                      : kF16[(lane + 2 * rot) % kF16.size()])
            << c.name << " lane " << lane;
      }
    }
  }
}

void check_all_mods(const Case &c, uint64_t exec) {
  // Only src0/src1 carry abs/neg (vdst is accumulator); skip src2 bit.
  for (uint32_t abs = 0; abs < 4; ++abs) {
    for (uint32_t neg = 0; neg < 4; ++neg) {
      for (uint32_t omod = 0; omod < 4; ++omod) {
        for (uint32_t clamp = 0; clamp < 2; ++clamp) {
          check_case(c, abs, neg, omod, clamp, exec);
        }
      }
    }
  }
}

TEST(Vop3FmacSimdCorrectness, FullExec) {
  for (const auto &c : kCases) {
    check_all_mods(c, /*exec=*/~0ULL);
  }
}

TEST(Vop3FmacSimdCorrectness, PartialExec) {
  for (const auto &c : kCases) {
    check_case(c, /*abs=*/0, /*neg=*/0, /*omod=*/0, /*clamp=*/0, /*exec=*/0xA5A5'F0F0'1234'8001ULL);
  }
}

TEST(Vop3FmacSimdCorrectness, VMacF16LowDstZeroesHighHalf) {
  auto execute = []() -> std::array<uint64_t, WF_SIZE> {
    Fixture fx;
    if (::testing::Test::HasFatalFailure()) {
      return {};
    }
    uint32_t words[4] = {0u, 0u, 0u, 0u};
    vop3_encode(/*op=*/291, /*vdst=*/kAccVgpr, /*src0=*/256, /*src1=*/257, /*abs=*/0, /*neg=*/0,
                /*omod=*/0, /*clamp=*/0, words);
    Instruction *inst = decode_valid(*fx.decoder, words);
    EXPECT_NE(inst, nullptr) << "v_mac_f16_vop3 decode failed";
    auto out = fx.run(inst, Kind::F16, /*rot=*/0, /*exec=*/~0ULL);
    delete inst;
    return out;
  };

  const auto result = execute();
  for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
    EXPECT_EQ(result[lane] & 0xffff0000u, 0u)
        << "lane " << lane << ": low-half v_mac_f16_vop3 must clear stale high-half bits";
  }
}
} // namespace
