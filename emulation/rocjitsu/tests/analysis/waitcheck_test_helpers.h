// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "../amdhsa_metadata_test_util.h"
#include "../tools/waitcheck_fixture.h"
#include "decode_test_util.h"
#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/analysis/control_flow.h"
#include "rocjitsu/code/analysis/def_use_chain.h"
#include "rocjitsu/code/analysis/indirect_branch_discovery.h"
#include "rocjitsu/code/analysis/waitcheck.h"
#include "rocjitsu/code/analysis/waitcheck/byte_interval.h"
#include "rocjitsu/code/basic_block.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/builders/spill_builders.h"
#include "rocjitsu/code/code_object.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_selectors.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace waitcheck_helpers {

using namespace rocjitsu;

class TestTextSection : public Section {
public:
  TestTextSection(std::unique_ptr<char[]> data, std::size_t size)
      : Section(".text", std::move(data)), size_(size) {}

  std::size_t size() const override { return size_; }
  uint32_t sectionHeaderNameIdx() const override { return 0; }
  uint64_t sectionOffset() const override { return 0; }

private:
  std::size_t size_;
};

class TestCodeObject : public CodeObject {
public:
  explicit TestCodeObject(const std::vector<uint32_t> &words) {
    const auto byte_size = words.size() * sizeof(uint32_t);
    image_.resize(byte_size);
    std::memcpy(image_.data(), words.data(), byte_size);

    auto data = std::make_unique<char[]>(byte_size);
    std::memcpy(data.get(), words.data(), byte_size);
    sections_.push_back(std::make_unique<TestTextSection>(std::move(data), byte_size));
    text_sections_.push_back(sections_.back().get());
  }
};

template <typename T> void append_inst(std::vector<uint32_t> &words, const T &inst) {
  static_assert(sizeof(T) % sizeof(uint32_t) == 0);
  std::array<uint32_t, sizeof(T) / sizeof(uint32_t)> encoded =
      std::bit_cast<std::array<uint32_t, sizeof(T) / sizeof(uint32_t)>>(inst);
  words.reserve(words.size() + encoded.size());
  for (uint32_t word : encoded) {
    words.push_back(word);
  }
}

[[nodiscard]] inline rdna4::SoppMachineInst sopp(uint32_t op, uint32_t simm16 = 0) {
  rdna4::SoppMachineInst inst{};
  inst.encoding = 0x17F;
  inst.op = op;
  inst.simm16 = simm16;
  return inst;
}

[[nodiscard]] inline rdna4::SoppMachineInst s_endpgm() { return sopp(48, 0); }

[[nodiscard]] inline rdna4::SoppMachineInst s_wait_idle() { return sopp(10, 0); }

[[nodiscard]] inline rdna4::SoppMachineInst s_set_vgpr_msb(uint32_t mode) { return sopp(6, mode); }

[[nodiscard]] constexpr uint32_t hwreg(uint32_t id, uint32_t offset, uint32_t size) {
  return (id & 0x3fu) | ((offset & 0x1fu) << 6u) | (((size - 1u) & 0x1fu) << 11u);
}

[[nodiscard]] inline rdna4::SopkInstLiteralMachineInst s_setreg_imm32_b32(uint32_t reg,
                                                                          uint32_t value) {
  rdna4::SopkInstLiteralMachineInst inst{};
  inst.encoding = 0xb;
  inst.op = 19;
  inst.simm16 = reg;
  inst.simm32 = value;
  return inst;
}

[[nodiscard]] constexpr uint32_t vgpr_msb_mode(uint32_t src0, uint32_t src1, uint32_t src2,
                                               uint32_t dst) {
  return (src0 & 0x3u) | ((src1 & 0x3u) << 2u) | ((src2 & 0x3u) << 4u) | ((dst & 0x3u) << 6u);
}

[[nodiscard]] inline std::string access_name(WaitcheckAccessKind access) {
  switch (access) {
  case WaitcheckAccessKind::Use:
    return "use";
  case WaitcheckAccessKind::Def:
    return "def";
  case WaitcheckAccessKind::MemoryOrder:
    return "memory-order";
  case WaitcheckAccessKind::ProgramEnd:
    return "program-end";
  case WaitcheckAccessKind::ControlTransfer:
    return "control-transfer";
  }
  return "unknown";
}

[[nodiscard]] inline std::string diagnostic_summary(const WaitcheckReport &report) {
  std::string result;
  for (const auto &diag : report.diagnostics) {
    result += '\n';
    result += std::string(wait_counter_name(diag.counter));
    result += '/';
    result += access_name(diag.access);
    result += " required=";
    result += std::to_string(diag.required_count);
    result += " at ";
    result += diag.instruction;
    result += " from ";
    result += diag.producer_instruction;
    if (!diag.message.empty()) {
      result += ": ";
      result += diag.message;
    }
  }
  return result;
}

[[nodiscard]] inline WaitcheckReport analyze_gfx1250_normal(const std::vector<uint32_t> &program) {
  TestCodeObject code_object(program);
  WaitcheckOptions options;
  options.concrete_gpu_target = ROCJITSU_CODE_TARGET_GFX1250;
  return analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna5, options);
}

constexpr std::array<uint32_t, 4> kGfx1250ScaledWmma{
    0xcc3a0200u,
    0x42020d04u,
    0xcc336008u,
    0x04223110u,
};

inline WaitcheckReport
check_gfx942_kernarg(std::vector<uint32_t> words, uint32_t size = 16, uint16_t properties = 8,
                     std::initializer_list<test::MetadataKernel> metadata = {}) {
  words.push_back(0xbf8cc07f);  // s_waitcnt lgkmcnt(0)
  words.push_back(0xBF810000u); // s_endpgm
  auto image = waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX942);
  Elf64_Ehdr header{};
  std::memcpy(&header, image.data(), sizeof(header));
  Elf64_Shdr rodata{};
  std::memcpy(&rodata, image.data() + header.e_shoff + 2 * sizeof(rodata), sizeof(rodata));
  const size_t kd = rodata.sh_offset;
  std::memcpy(image.data() + kd + offsetof(amdhsa::kernel_descriptor_t, kernarg_size), &size,
              sizeof(size));
  std::memcpy(image.data() + kd + offsetof(amdhsa::kernel_descriptor_t, kernel_code_properties),
              &properties, sizeof(properties));
  if (metadata.size()) {
    image = test::with_resource_metadata(image, metadata);
  }
  const AmdGpuCodeObject object(image.data(), image.size());
  return analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna3);
}

[[nodiscard]] inline rdna4::Vop1MachineInst v_mov_b32(uint32_t vdst, uint32_t src_vgpr) {
  rdna4::Vop1MachineInst inst{};
  inst.encoding = 0x3F;
  inst.op = 1;
  inst.vdst = vdst;
  inst.src0 = 256 + src_vgpr;
  return inst;
}

[[nodiscard]] inline rdna4::Vop1MachineInst v_sqrt_f32(uint32_t vdst, uint32_t src_vgpr) {
  rdna4::Vop1MachineInst inst{};
  inst.encoding = 0x3F;
  inst.op = 51;
  inst.vdst = vdst;
  inst.src0 = 256 + src_vgpr;
  return inst;
}

[[nodiscard]] inline rdna4::Vop1MachineInst v_exp_f32(uint32_t vdst, uint32_t src_vgpr) {
  rdna4::Vop1MachineInst inst{};
  inst.encoding = 0x3F;
  inst.op = 37;
  inst.vdst = vdst;
  inst.src0 = 256 + src_vgpr;
  return inst;
}

[[nodiscard]] inline rdna4::Vop1MachineInst v_sqrt_f64(uint32_t vdst, uint32_t src_vgpr) {
  rdna4::Vop1MachineInst inst{};
  inst.encoding = 0x3F;
  inst.op = 52;
  inst.vdst = vdst;
  inst.src0 = 256 + src_vgpr;
  return inst;
}

[[nodiscard]] inline rdna4::Vop2MachineInst v_add_f32_e32(uint32_t vdst, uint32_t src0,
                                                          uint32_t vsrc1) {
  auto inst = std::bit_cast<rdna4::Vop2MachineInst>(0x06000000U);
  inst.vdst = vdst;
  inst.src0 = src0;
  inst.vsrc1 = vsrc1;
  return inst;
}

[[nodiscard]] inline rdna4::Vop2MachineInst v_cndmask_b32_e32(uint32_t vdst, uint32_t src0,
                                                              uint32_t vsrc1) {
  auto inst = std::bit_cast<rdna4::Vop2MachineInst>(0x02000000U);
  inst.vdst = vdst;
  inst.src0 = src0;
  inst.vsrc1 = vsrc1;
  return inst;
}

[[nodiscard]] inline rdna4::VopcMachineInst v_cmp_gt_u32_e32(uint32_t src0, uint32_t vsrc1) {
  auto inst = std::bit_cast<rdna4::VopcMachineInst>(0x7C980000U);
  inst.src0 = src0;
  inst.vsrc1 = vsrc1;
  return inst;
}

[[nodiscard]] inline rdna4::Sop1MachineInst s_mov_b32(uint32_t sdst, uint32_t ssrc0) {
  auto inst = std::bit_cast<rdna4::Sop1MachineInst>(0xBE800000U);
  inst.sdst = sdst;
  inst.ssrc0 = ssrc0;
  return inst;
}

[[nodiscard]] inline rdna4::Sop1MachineInst s_or_saveexec_b32(uint32_t sdst, uint32_t ssrc0) {
  auto inst = std::bit_cast<rdna4::Sop1MachineInst>(0xBE802200U);
  inst.sdst = sdst;
  inst.ssrc0 = ssrc0;
  return inst;
}

[[nodiscard]] inline rdna4::Sop1MachineInst s_mov_b64_exec_from_s0() {
  auto inst = std::bit_cast<rdna4::Sop1MachineInst>(0xBE800100U);
  inst.sdst = 126; // exec_lo
  inst.ssrc0 = 0;
  return inst;
}

[[nodiscard]] inline cdna4::Sop2MachineInst s_or_b32_exec_lo(uint32_t ssrc1) {
  cdna4::Sop2MachineInst inst{};
  inst.encoding = 2;
  inst.op = 14;
  inst.sdst = 126;  // EXEC_LO
  inst.ssrc0 = 126; // EXEC_LO
  inst.ssrc1 = ssrc1;
  return inst;
}

[[nodiscard]] inline rdna4::Sop1MachineInst s_barrier_signal_isfirst(uint32_t barrier_id) {
  auto inst = std::bit_cast<rdna4::Sop1MachineInst>(0xBE804F00U);
  inst.ssrc0 = barrier_id + 128u;
  return inst;
}

[[nodiscard]] inline rdna4::Sop1MachineInst s_sendmsg_rtn_b32(uint32_t sdst) {
  auto inst = std::bit_cast<rdna4::Sop1MachineInst>(0xBE804C00U);
  inst.sdst = sdst;
  inst.ssrc0 = 1;
  return inst;
}

[[nodiscard]] inline rdna4::Sop1MachineInst s_sendmsg_rtn_b64(uint32_t sdst) {
  auto inst = std::bit_cast<rdna4::Sop1MachineInst>(0xBE804D00U);
  inst.sdst = sdst;
  inst.ssrc0 = 1;
  return inst;
}

[[nodiscard]] inline rdna4::Sop2MachineInst s_cselect_b32(uint32_t sdst) {
  auto inst = std::bit_cast<rdna4::Sop2MachineInst>(0x98000000U);
  inst.sdst = sdst;
  inst.ssrc0 = 129; // literal 1
  inst.ssrc1 = 128; // literal 0
  return inst;
}

[[nodiscard]] inline rdna4::SopcMachineInst s_cmp_eq_u32(uint32_t ssrc0, uint32_t ssrc1) {
  auto inst = std::bit_cast<rdna4::SopcMachineInst>(0xBF060000U);
  inst.ssrc0 = ssrc0;
  inst.ssrc1 = ssrc1;
  return inst;
}

[[nodiscard]] inline rdna4::SopcMachineInst s_cmp_ge_u32(uint32_t ssrc0, uint32_t ssrc1) {
  auto inst = std::bit_cast<rdna4::SopcMachineInst>(0xBF090000U);
  inst.ssrc0 = ssrc0;
  inst.ssrc1 = ssrc1;
  return inst;
}

[[nodiscard]] inline rdna4::SmemMachineInst s_load_b32(uint32_t sdata, uint32_t sbase) {
  auto inst =
      std::bit_cast<rdna4::SmemMachineInst>(std::array<uint32_t, 2>{0xF4000000U, 0xF8000000U});
  inst.sdata = sdata;
  inst.sbase = sbase;
  return inst;
}

inline void append_s_buffer_load_b128_s8_s12_imm48(std::vector<uint32_t> &program) {
  program.push_back(0xF4124206u);
  program.push_back(0xF8000030u);
}

inline void append_s_buffer_load_b64_s20_s12_imm64(std::vector<uint32_t> &program) {
  program.push_back(0xF4122506u);
  program.push_back(0xF8000040u);
}

inline void append_s_buffer_load_b128_s16_s8_imm32(std::vector<uint32_t> &program) {
  program.push_back(0xF4024404u);
  program.push_back(0xF8000020u);
}

inline void append_s_buffer_load_b128_s0_s8_imm0(std::vector<uint32_t> &program) {
  program.push_back(0xF4024004u);
  program.push_back(0xF8000000u);
}

inline void append_s_load_b64_s2_s16_imm196(std::vector<uint32_t> &program) {
  program.push_back(0xF4002088u);
  program.push_back(0xF80000C4u);
}

inline void append_v_cndmask_b32_e64_v6_0_1_s(std::vector<uint32_t> &program, uint32_t selector) {
  program.push_back(0xD5010006u);
  program.push_back(0x00010280u | (selector << 18u));
}

inline void append_v_sub_co_u32_v0_s0_v0_v8(std::vector<uint32_t> &program) {
  program.push_back(0xD7010000u);
  program.push_back(0x02021100u);
}

inline void append_v_sub_co_ci_u32_v1_null_v1_v12_s0(std::vector<uint32_t> &program) {
  program.push_back(0xD5217C01u);
  program.push_back(0x00021901u);
}

inline void append_v_div_scale_f32_v5_s2_s8_s9_s8(std::vector<uint32_t> &program) {
  program.push_back(0xD6FC0205u);
  program.push_back(0x00201208u);
}

inline void append_v_cmp_gt_u32_sdst_s5_v12(std::vector<uint32_t> &program, uint32_t sdst) {
  program.push_back(0xD44C0000u | sdst);
  program.push_back(0x02021805u);
}

inline void append_v_cmp_gt_u32_s2_s5_v12(std::vector<uint32_t> &program) {
  append_v_cmp_gt_u32_sdst_s5_v12(program, 2);
}

inline void append_v_mad_co_s2(std::vector<uint32_t> &program, uint16_t opcode) {
  const auto inst = rdna4::build_vop3_sdst_enc(
      opcode, {.vdst = 0, .sdst = 2, .src0 = 256, .src1 = 257, .src2 = 258});
  program.insert(program.end(), inst.begin(), inst.end());
}

inline void append_v_dual_cndmask_b32_v2_v1_v2_dual_mov_b32_v1_0(std::vector<uint32_t> &program) {
  program.push_back(0xCA500501u);
  program.push_back(0x02000080u);
}

inline void
append_v_dual_add_nc_u32_v11_1_v10_cndmask_v8_v8_v12_s0(std::vector<uint32_t> &program) {
  program.push_back(0xCF409081u);
  program.push_back(0x000A0108u);
  program.push_back(0x08000C0Bu);
}

inline void append_v_cndmask_b32_v8_v8_v12_s0(std::vector<uint32_t> &program) {
  program.push_back(0xD5010008u);
  program.push_back(0x00021908u);
}

inline void append_v_cndmask_b16_v1_v1_v14_s2(std::vector<uint32_t> &program) {
  program.push_back(0xD65D0001u);
  program.push_back(0x000A1D01u);
}

inline void append_v_and_b16_v134_ff_v134(std::vector<uint32_t> &program) {
  program.push_back(0xD7620086u);
  program.push_back(0x02030CFFu);
  program.push_back(0x000000FFu);
}

inline void append_v_dual_lshlrev_b32_v17_2_v9_dual_mov_b32_v9_s11(std::vector<uint32_t> &program) {
  program.push_back(0xCF448082u);
  program.push_back(0x0009000Bu);
  program.push_back(0x09000011u);
}

inline void append_buffer_load_b128_v32_v7_s4_offen(std::vector<uint32_t> &program) {
  program.push_back(0xC405C07Cu);
  program.push_back(0x40800820u);
  program.push_back(0x00000007u);
}

[[nodiscard]] inline rdna4::VglobalMachineInst global_load_b32(uint32_t vdst, uint32_t vaddr = 8,
                                                               uint32_t saddr = 0) {
  rdna4::VglobalMachineInst inst{};
  inst.encoding = 0xEE;
  inst.op = 20;
  inst.vdst = vdst;
  inst.vaddr = vaddr;
  inst.saddr = saddr;
  return inst;
}

inline void append_global_load_b64_v8_v7_s0_offset16(std::vector<uint32_t> &program) {
  program.push_back(0xEE054080u);
  program.push_back(0x00000008u);
  program.push_back(0x00001007u);
}

inline void append_global_load_b128_v2_v7_s0(std::vector<uint32_t> &program) {
  program.push_back(0xEE05C080u);
  program.push_back(0x00000002u);
  program.push_back(0x00000007u);
}

inline void append_global_load_b128_v6_v137_s2(std::vector<uint32_t> &program) {
  program.push_back(0xEE05C002u);
  program.push_back(0x00000006u);
  program.push_back(0x00000089u);
}

inline void append_global_loads(std::vector<uint32_t> &program, uint32_t count,
                                uint32_t first_vdst) {
  for (uint32_t i = 0; i < count; ++i) {
    append_inst(program, global_load_b32(first_vdst + i));
  }
}

[[nodiscard]] inline rdna4::VscratchMachineInst scratch_load_b32(uint32_t vdst) {
  auto inst = std::bit_cast<rdna4::VscratchMachineInst>(std::array<uint32_t, 3>{0xED050000U, 0, 0});
  inst.vdst = vdst;
  inst.vaddr = 8;
  inst.saddr = 0;
  return inst;
}

[[nodiscard]] inline rdna4::VscratchMachineInst scratch_load_b128_off(uint32_t vdst) {
  auto inst = std::bit_cast<rdna4::VscratchMachineInst>(std::array<uint32_t, 3>{0xED05C000U, 0, 0});
  inst.vdst = vdst;
  inst.vaddr = 0;
  inst.saddr = 64;
  return inst;
}

[[nodiscard]] inline rdna4::VglobalMachineInst global_store_b32(uint32_t vsrc, uint32_t vaddr = 8,
                                                                uint32_t saddr = 0) {
  auto inst = std::bit_cast<rdna4::VglobalMachineInst>(std::array<uint32_t, 3>{0xEE068000U, 0, 0});
  inst.vsrc = vsrc;
  inst.vaddr = vaddr;
  inst.saddr = saddr;
  return inst;
}

[[nodiscard]] inline rdna4::VglobalMachineInst global_atomic_add_u32(uint32_t vsrc,
                                                                     uint32_t vaddr = 8,
                                                                     uint32_t saddr = 124,
                                                                     bool returns_value = false) {
  auto inst = std::bit_cast<rdna4::VglobalMachineInst>(std::array<uint32_t, 3>{0xEE0D4000U, 0, 0});
  inst.vdst = vsrc;
  inst.vsrc = vsrc;
  inst.vaddr = vaddr;
  inst.saddr = saddr;
  inst.th = returns_value ? 1 : 0;
  return inst;
}

[[nodiscard]] inline cdna5::VbufferMachineInst buffer_atomic_add_u32(uint32_t vdata,
                                                                     bool returns_value = true) {
  auto inst = std::bit_cast<cdna5::VbufferMachineInst>(std::array<uint32_t, 3>{0xC40D4000U, 0, 0});
  inst.vdata = vdata;
  inst.vaddr = 8;
  inst.rsrc = 40;
  inst.soffset = 124;
  inst.offen = 1;
  inst.th = returns_value ? 1 : 0;
  return inst;
}

[[nodiscard]] inline std::vector<uint8_t>
make_gfx12_with_vgpr_allocation(const std::vector<uint32_t> &program, uint32_t machine,
                                rocjitsu::IsaFamily arch, bool wave32, uint32_t vgprs) {
  auto image = waitcheck_test::make_gfx_code_object(program, machine, wave32,
                                                    /*allocation_alias=*/false);
  Elf64_Ehdr header{};
  std::memcpy(&header, image.data(), sizeof(header));
  Elf64_Shdr rodata{};
  std::memcpy(&rodata, image.data() + header.e_shoff + 2 * sizeof(rodata), sizeof(rodata));
  amdhsa::kernel_descriptor_t descriptor{};
  std::memcpy(&descriptor, image.data() + rodata.sh_offset, sizeof(descriptor));
  const uint32_t granule =
      descriptor_vgpr_count_granule_for_wavefront(arch, wave32 ? 32 : 64).value();
  descriptor.compute_pgm_rsrc1 =
      (descriptor.compute_pgm_rsrc1 & ~uint32_t{63}) | (vgprs / granule - 1);
  std::memcpy(image.data() + rodata.sh_offset, &descriptor, sizeof(descriptor));
  return test::with_resource_metadata(image, {{"waitcheck", 0, 128, vgprs}});
}

[[nodiscard]] inline WaitcheckReport
analyze_gfx12_with_vgpr_allocation(const std::vector<uint32_t> &program, uint32_t machine,
                                   rocjitsu::IsaFamily arch, bool wave32, uint32_t vgprs,
                                   WaitcheckOptions options = {}) {
  const auto image = make_gfx12_with_vgpr_allocation(program, machine, arch, wave32, vgprs);
  const AmdGpuCodeObject object(image.data(), image.size());
  return analyze_waitcnts_for_kernel(object, arch, 0, options);
}

[[nodiscard]] inline std::array<uint32_t, 2> s_prefetch_data() { return {0xF404C000U, 0}; }

inline void append_global_stores(std::vector<uint32_t> &program, uint32_t count,
                                 uint32_t first_vsrc) {
  for (uint32_t i = 0; i < count; ++i) {
    append_inst(program, global_store_b32(first_vsrc + i));
  }
}

[[nodiscard]] inline std::array<uint32_t, 3> global_inv() { return {0xEE0AC07CU, 0, 0}; }

[[nodiscard]] inline std::array<uint32_t, 3> global_wb() { return {0xEE0B007CU, 0, 0}; }

[[nodiscard]] inline std::array<uint32_t, 3> global_wbinv() { return {0xEE13C07CU, 0, 0}; }

[[nodiscard]] inline rdna4::VflatMachineInst flat_load_b32(uint32_t vdst) {
  auto inst = std::bit_cast<rdna4::VflatMachineInst>(std::array<uint32_t, 3>{0xEC050000U, 0, 0});
  inst.vdst = vdst;
  inst.vaddr = 8;
  return inst;
}

[[nodiscard]] inline rdna4::VflatMachineInst flat_store_b32(uint32_t vsrc) {
  auto inst = std::bit_cast<rdna4::VflatMachineInst>(std::array<uint32_t, 3>{0xEC068000U, 0, 0});
  inst.vsrc = vsrc;
  inst.vaddr = 8;
  return inst;
}

[[nodiscard]] inline rdna4::VdsMachineInst ds_load_b32(uint32_t vdst, uint32_t addr) {
  auto inst = std::bit_cast<rdna4::VdsMachineInst>(std::array<uint32_t, 2>{0xD8D80000U, 0});
  inst.vdst = vdst;
  inst.addr = addr;
  return inst;
}

inline void append_gfx1250_ds_bpermute_b32(std::vector<uint32_t> &program, uint32_t vdst,
                                           uint32_t addr, uint32_t data) {
  program.push_back(0xDACC0000U);
  program.push_back((vdst << 24U) | (data << 8U) | addr);
}

inline void append_ds_loads(std::vector<uint32_t> &program, uint32_t count, uint32_t addr) {
  for (uint32_t i = 0; i < count; ++i) {
    append_inst(program, ds_load_b32(i, addr));
  }
}

[[nodiscard]] inline rdna4::VdsMachineInst ds_store_b32(uint32_t addr, uint32_t data0) {
  auto inst = std::bit_cast<rdna4::VdsMachineInst>(std::array<uint32_t, 2>{0xD8340000U, 0});
  inst.addr = addr;
  inst.data0 = data0;
  return inst;
}

[[nodiscard]] inline rdna4::VdsMachineInst ds_swizzle_b32(uint32_t vdst, uint32_t addr) {
  auto inst = std::bit_cast<rdna4::VdsMachineInst>(std::array<uint32_t, 2>{0xD8D40000U, 0});
  inst.vdst = vdst;
  inst.addr = addr;
  return inst;
}

[[nodiscard]] inline rdna4::VdsMachineInst ds_nop() {
  return std::bit_cast<rdna4::VdsMachineInst>(std::array<uint32_t, 2>{0xD8500000U, 0});
}

inline void append_global_load_async_to_lds_b32(std::vector<uint32_t> &program) {
  program.insert(program.end(), {0xEE180000u, 0x00000000u, 0x00000800u});
}

inline void append_global_store_async_from_lds_b32(std::vector<uint32_t> &program) {
  program.insert(program.end(), {0xEE190000u, 0x00000000u, 0x00000800u});
}

inline void append_ds_atomic_async_barrier_arrive_b64(std::vector<uint32_t> &program) {
  program.insert(program.end(), {0xD9580000u, 0x00000000u});
}

inline void append_tensor_load_to_lds(std::vector<uint32_t> &program) {
  program.insert(program.end(), {0xD0710001u, 0x7C000000u, 0x7C7C0C00u});
}

inline void append_tensor_store_from_lds(std::vector<uint32_t> &program) {
  program.insert(program.end(), {0xD0714001u, 0x7C000000u, 0x7C7C0C08u});
}

[[nodiscard]] inline rdna4::SoppMachineInst s_wait_asynccnt(uint32_t count) {
  return sopp(74, count);
}

[[nodiscard]] inline rdna4::SoppMachineInst s_wait_tensorcnt(uint32_t count) {
  return sopp(75, count);
}

[[nodiscard]] inline rdna4::VdsdirMachineInst ds_param_load(uint32_t vdst) {
  auto inst = std::bit_cast<rdna4::VdsdirMachineInst>(0xCE000000U);
  inst.vdst = vdst;
  inst.wait_va_vdst = 15;
  inst.wait_vm_vsrc = 1;
  return inst;
}

[[nodiscard]] inline rdna4::VdsdirMachineInst
ds_param_load_with_waits(uint32_t vdst, uint32_t wait_va_vdst, uint32_t wait_vm_vsrc) {
  auto inst = ds_param_load(vdst);
  inst.wait_va_vdst = wait_va_vdst;
  inst.wait_vm_vsrc = wait_vm_vsrc;
  return inst;
}

[[nodiscard]] inline rdna4::VdsdirMachineInst ds_direct_load(uint32_t vdst) {
  auto inst = std::bit_cast<rdna4::VdsdirMachineInst>(0xCE100000U);
  inst.vdst = vdst;
  inst.wait_va_vdst = 15;
  inst.wait_vm_vsrc = 1;
  return inst;
}

inline void append_ds_direct_loads(std::vector<uint32_t> &program, uint32_t count,
                                   uint32_t first_vdst) {
  for (uint32_t i = 0; i < count; ++i) {
    append_inst(program, ds_direct_load(first_vdst + i));
  }
}

[[nodiscard]] inline rdna4::VinterpMachineInst v_interp_p10_f32(uint32_t vdst, uint32_t src0,
                                                                uint32_t wait_exp) {
  auto inst = std::bit_cast<rdna4::VinterpMachineInst>(std::array<uint32_t, 2>{0xCD000000U, 0});
  inst.vdst = vdst;
  inst.src0 = 256 + src0;
  inst.src1 = 256;
  inst.src2 = 256;
  inst.wait_exp = wait_exp;
  return inst;
}

[[nodiscard]] inline rdna4::VsampleMachineInst image_sample(uint32_t vdata) {
  auto inst = std::bit_cast<rdna4::VsampleMachineInst>(std::array<uint32_t, 3>{0xE406C000U, 0, 0});
  inst.vdata = vdata;
  inst.vaddr0 = 200;
  return inst;
}

[[nodiscard]] inline rdna4::VsampleMachineInst image_msaa_load(uint32_t vdata) {
  auto inst = std::bit_cast<rdna4::VsampleMachineInst>(std::array<uint32_t, 3>{0xE4060000U, 0, 0});
  inst.vdata = vdata;
  inst.rsrc = 0;
  inst.vaddr0 = 200;
  return inst;
}

inline void append_image_samples(std::vector<uint32_t> &program, uint32_t count,
                                 uint32_t first_vdata) {
  for (uint32_t i = 0; i < count; ++i) {
    append_inst(program, image_sample(first_vdata + i));
  }
}

[[nodiscard]] inline rdna4::VimageMachineInst image_load(uint32_t vdata) {
  auto inst = std::bit_cast<rdna4::VimageMachineInst>(std::array<uint32_t, 3>{0xD0000000U, 0, 0});
  inst.dmask = 0xf;
  inst.vdata = vdata;
  inst.rsrc = 0;
  return inst;
}

[[nodiscard]] inline rdna4::VimageMachineInst image_atomic_add_uint(uint32_t vdata) {
  auto inst = std::bit_cast<rdna4::VimageMachineInst>(std::array<uint32_t, 3>{0xD0030000U, 0, 0});
  inst.dmask = 1;
  inst.vdata = vdata;
  inst.rsrc = 0;
  inst.vaddr0 = 200;
  inst.th = 1; // Return the pre-operation value.
  return inst;
}

[[nodiscard]] inline rdna4::VimageMachineInst image_bvh_intersect_ray(uint32_t vdata) {
  auto inst = std::bit_cast<rdna4::VimageMachineInst>(std::array<uint32_t, 3>{0xD0064000U, 0, 0});
  inst.vdata = vdata;
  inst.vaddr0 = 200;
  inst.vaddr1 = 204;
  inst.vaddr2 = 208;
  inst.vaddr3 = 212;
  inst.vaddr4 = 216;
  return inst;
}

inline void append_image_bvhs(std::vector<uint32_t> &program, uint32_t count,
                              uint32_t first_vdata) {
  for (uint32_t i = 0; i < count; ++i) {
    append_inst(program, image_bvh_intersect_ray(first_vdata + 4 * i));
  }
}

[[nodiscard]] inline rdna4::VimageMachineInst image_store_b32(uint32_t vdata) {
  auto inst = std::bit_cast<rdna4::VimageMachineInst>(std::array<uint32_t, 3>{0xD0018000U, 0, 0});
  inst.dmask = 1;
  inst.vdata = vdata;
  inst.rsrc = 0;
  return inst;
}

[[nodiscard]] inline rdna4::VexportMachineInst export_mrt0_v0() {
  rdna4::VexportMachineInst inst{};
  inst.encoding = 0x3e;
  inst.en = 1;
  inst.tgt = 0;
  inst.done = 1;
  inst.vsrc0 = 0;
  return inst;
}

[[nodiscard]] inline std::vector<uint32_t>
words(std::initializer_list<rdna4::SoppMachineInst> insts) {
  std::vector<uint32_t> result;
  for (const auto &inst : insts) {
    append_inst(result, inst);
  }
  return result;
}

[[nodiscard]] inline rdna4::SoppMachineInst s_wait_alu_sa_sdst_0() {
  return sopp(8, 0xff9e); // depctr_sa_sdst(0)
}

[[nodiscard]] inline rdna4::SoppMachineInst s_wait_alu_va_vcc_0() {
  return sopp(8, 0xff9d); // depctr_va_vcc(0)
}

[[nodiscard]] inline rdna4::SoppMachineInst s_wait_alu_va_sdst_0() {
  return sopp(8, 0xf19f); // depctr_va_sdst(0)
}

[[nodiscard]] inline rdna4::SoppMachineInst s_wait_alu_vm_vsrc(uint32_t count) {
  return sopp(8, 0xff83u | (count << 2u));
}

[[nodiscard]] inline rdna4::SoppMachineInst s_wait_alu_vm_vsrc_0() { return s_wait_alu_vm_vsrc(0); }

[[nodiscard]] inline rdna4::SoppMachineInst s_delay_alu(uint32_t simm16) { return sopp(7, simm16); }

[[nodiscard]] inline rdna4::SoppMachineInst s_wait_xcnt(uint32_t count) { return sopp(69, count); }

[[nodiscard]] inline rdna4::SoppMachineInst s_wait_xcnt_0() { return s_wait_xcnt(0); }

[[nodiscard]] inline std::vector<uint32_t>
gfx1201_swappc_valu_sgpr_boundary_program(bool include_wait) {
  constexpr uint16_t kTargetSreg = 8;
  constexpr uint16_t kReturnSreg = 30;
  constexpr uint16_t kLiteralOperand = 255;
  constexpr uint16_t kInlineInt0 = 128;

  std::vector<uint32_t> program;
  program.push_back(build_s_getpc_b64(kTargetSreg, rocjitsu::IsaFamily::Rdna4).value());
  program.push_back(
      build_s_add_u32(kTargetSreg, kTargetSreg, kLiteralOperand, rocjitsu::IsaFamily::Rdna4)
          .value());
  const size_t delta_word = program.size();
  program.push_back(0);
  program.push_back(
      build_s_addc_u32(kTargetSreg + 1, kTargetSreg + 1, kInlineInt0, rocjitsu::IsaFamily::Rdna4)
          .value());
  append_inst(program, v_add_f32_e32(/*vdst=*/0, /*src0=*/2, /*vsrc1=*/0));
  const auto readlane =
      build_v_readlane_b32(/*sdst=*/2, /*vsrc=*/40, /*lane=*/0, rocjitsu::IsaFamily::Rdna4);
  if (readlane.failed()) {
    return {};
  }
  program.insert(program.end(), readlane.value().begin(), readlane.value().end());
  if (include_wait) {
    append_inst(program, s_wait_alu_va_sdst_0());
  }
  program.push_back(
      build_s_swappc_b64(kReturnSreg, kTargetSreg, rocjitsu::IsaFamily::Rdna4).value());
  append_inst(program, s_endpgm());
  const uint64_t helper_offset = program.size() * sizeof(uint32_t);
  constexpr uint64_t kGetpcResultOffset = sizeof(uint32_t);
  program[delta_word] = static_cast<uint32_t>(helper_offset - kGetpcResultOffset);
  program.push_back(build_s_setpc_b64(kReturnSreg, rocjitsu::IsaFamily::Rdna4).value());
  return program;
}

[[nodiscard]] inline std::vector<uint32_t>
gfx1201_call_valu_sgpr_boundary_program(bool include_wait) {
  constexpr uint16_t kReturnSreg = 30;
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(/*vdst=*/0, /*src0=*/2, /*vsrc1=*/0));
  const auto readlane =
      build_v_readlane_b32(/*sdst=*/2, /*vsrc=*/40, /*lane=*/0, rocjitsu::IsaFamily::Rdna4);
  if (readlane.failed()) {
    return {};
  }
  program.insert(program.end(), readlane.value().begin(), readlane.value().end());
  if (include_wait) {
    append_inst(program, s_wait_alu_va_sdst_0());
  }
  program.push_back(
      build_s_call_b64(kReturnSreg, /*offset_dwords=*/1, rocjitsu::IsaFamily::Rdna4).value());
  append_inst(program, s_endpgm());
  program.push_back(build_s_setpc_b64(kReturnSreg, rocjitsu::IsaFamily::Rdna4).value());
  return program;
}

inline void append_gfx950_s_waitcnt_vmcnt_0(std::vector<uint32_t> &program) {
  program.push_back(0xBF8C0F70u);
}

inline void append_gfx950_s_waitcnt_vmcnt_1(std::vector<uint32_t> &program) {
  program.push_back(0xBF8C0F71u);
}

inline void append_gfx950_s_waitcnt_lgkmcnt_0(std::vector<uint32_t> &program) {
  program.push_back(0xBF8CC07Fu);
}

inline void append_gfx950_s_waitcnt_lgkmcnt_1(std::vector<uint32_t> &program) {
  program.push_back(0xBF8CC17Fu);
}

inline void append_gfx950_s_waitcnt_lgkmcnt_2(std::vector<uint32_t> &program) {
  program.push_back(0xBF8CC27Fu);
}

inline void append_gfx950_s_waitcnt_expcnt_0(std::vector<uint32_t> &program) {
  program.push_back(0xBF8CCF0Fu);
}

inline void append_gfx950_buffer_load_dword_v0_v8_s0_offen(std::vector<uint32_t> &program) {
  program.push_back(0xE0501000u);
  program.push_back(0x80000008u);
}

inline void append_gfx950_global_atomic_add_x2(std::vector<uint32_t> &program, uint32_t vdst,
                                               uint32_t vaddr, uint32_t data, bool return_old) {
  cdna4::FlatMachineInst inst{};
  inst.encoding = 0x37;
  inst.seg = 2;
  inst.op = 98;
  inst.sc0 = return_old;
  inst.addr = vaddr;
  inst.data = data;
  inst.saddr = 0x7f;
  inst.vdst = vdst;
  append_inst(program, inst);
}

inline void append_gfx950_buffer_atomic_add(std::vector<uint32_t> &program, uint32_t vdata,
                                            bool return_old) {
  cdna4::MubufMachineInst inst{};
  inst.encoding = 0x38;
  inst.op = 66;
  inst.offen = 1;
  inst.sc0 = return_old;
  inst.vaddr = 8;
  inst.vdata = vdata;
  inst.srsrc = 0;
  inst.soffset = 0;
  append_inst(program, inst);
}

inline void append_gfx950_buffer_load_dword_v1_v8_s0_offen(std::vector<uint32_t> &program) {
  program.push_back(0xE0501000u);
  program.push_back(0x80000108u);
}

inline void append_gfx950_buffer_load_dword_v1_off_s0(std::vector<uint32_t> &program) {
  program.push_back(0xE0500000u);
  program.push_back(0x80000100u);
}

inline void append_gfx950_buffer_load_dword_v2_v0_s0_offen(std::vector<uint32_t> &program) {
  program.push_back(0xE0501000u);
  program.push_back(0x80000200u);
}

inline void append_gfx950_buffer_load_dwordx4_v0_s64_offen_lds(std::vector<uint32_t> &program) {
  program.push_back(0xE05D1000u);
  program.push_back(0x80100008u);
}

inline void append_gfx950_ds_read_b128_v18_v12_offset64(std::vector<uint32_t> &program) {
  program.push_back(0xD9FE0040u);
  program.push_back(0x1200000Cu);
}

inline void append_gfx950_ds_read_b128_v82_v13_offset64(std::vector<uint32_t> &program) {
  program.push_back(0xD9FE0040u);
  program.push_back(0x5200000Du);
}

inline void append_gfx950_ds_read_b128_v148_v13_offset1056(std::vector<uint32_t> &program) {
  program.push_back(0xD9FE0420u);
  program.push_back(0x9400000Du);
}

inline void append_gfx950_ds_read_b128_v90_v13_offset1120(std::vector<uint32_t> &program) {
  program.push_back(0xD9FE0460u);
  program.push_back(0x5A00000Du);
}

inline void append_gfx950_v_cvt_pk_bf16_f32_v86_v148_v149(std::vector<uint32_t> &program) {
  program.push_back(0xD2680056u);
  program.push_back(0x00032B94u);
}

inline void append_gfx950_v_cvt_pk_bf16_f32_v88_v90_v91(std::vector<uint32_t> &program) {
  program.push_back(0xD2680058u);
  program.push_back(0x0002B75Au);
}

inline void append_gfx950_v_mfma_f32_16x16x32_bf16_v16_acc_cd_0(std::vector<uint32_t> &program) {
  program.push_back(0xD3B50010u);
  program.push_back(0x04425D66u);
}

inline void append_gfx950_v_mfma_f32_16x16x32_bf16_acc16_acc_cd_1(std::vector<uint32_t> &program) {
  program.push_back(0xD3B58010u);
  program.push_back(0x04425D66u);
}

inline void append_gfx950_buffer_load_dword_v1_v1_s24_offen(std::vector<uint32_t> &program) {
  program.push_back(0xE0501000u);
  program.push_back(0x80060101u);
}

inline void append_gfx950_s_buffer_load_dwordx8_s0_s28_imm16(std::vector<uint32_t> &program) {
  program.push_back(0xC02E000Eu);
  program.push_back(0x00000010u);
}

inline void append_gfx950_s_buffer_load_dwordx8_s24_s28_imm16(std::vector<uint32_t> &program) {
  program.push_back(0xC02E060Eu);
  program.push_back(0x00000010u);
}

inline void append_gfx950_ds_read_b32_v0_v4(std::vector<uint32_t> &program) {
  program.push_back(0xD86C0000u);
  program.push_back(0x00000004u);
}

inline void append_gfx950_s_load_dword_s4_s0(std::vector<uint32_t> &program) {
  program.push_back(0xC0020100u);
  program.push_back(0x00000000u);
}

inline void append_gfx950_s_mov_b32_s8_s4(std::vector<uint32_t> &program) {
  program.push_back(0xBE880004u);
}

inline void append_gfx950_v_mov_b32_v1_v0(std::vector<uint32_t> &program) {
  program.push_back(0x7E020300u);
}

inline void append_gfx950_v_mov_b32_v0_v2(std::vector<uint32_t> &program) {
  program.push_back(0x7E000302u);
}

inline void append_gfx950_v_mov_b32_v8_v10(std::vector<uint32_t> &program) {
  program.push_back(0x7E10030Au);
}

inline void append_gfx942_s_waitcnt_vmcnt_0(std::vector<uint32_t> &program) {
  program.push_back(0xBF8C0F70u);
}

inline void append_gfx942_s_waitcnt_vmcnt_1(std::vector<uint32_t> &program) {
  program.push_back(0xBF8C0F71u);
}

inline void append_gfx942_s_waitcnt_lgkmcnt_0(std::vector<uint32_t> &program) {
  program.push_back(0xBF8CC07Fu);
}

inline void append_gfx942_buffer_load_dword_v0_v8_s0_offen(std::vector<uint32_t> &program) {
  program.push_back(0xE0501000u);
  program.push_back(0x80000008u);
}

inline void append_gfx942_buffer_load_dword(std::vector<uint32_t> &program, uint8_t vdst,
                                            uint8_t vaddr) {
  program.push_back(0xE0501000u);
  program.push_back(0x80010000u | (static_cast<uint32_t>(vdst) << 8u) | vaddr);
}

inline void append_gfx942_s_load_dword_s4_s0(std::vector<uint32_t> &program) {
  program.push_back(0xC0020100u);
  program.push_back(0x00000000u);
}

inline void append_gfx942_s_mov_b32_s8_s4(std::vector<uint32_t> &program) {
  program.push_back(0xBE880004u);
}

inline void append_gfx942_v_mov_b32_v1_v0(std::vector<uint32_t> &program) {
  program.push_back(0x7E020300u);
}

inline void append_gfx942_v_mov_b32_v4_v2(std::vector<uint32_t> &program) {
  program.push_back(0x7E080302u);
}

inline void append_gfx942_global_load_dword_v4_v2(std::vector<uint32_t> &program) {
  program.push_back(0xDC508000u);
  program.push_back(0x047F0002u);
}

inline void append_gfx942_ds_read_b32_v4_v0(std::vector<uint32_t> &program) {
  program.push_back(0xD86C0000u);
  program.push_back(0x04000000u);
}

inline void append_gfx942_v_mov_b32_v5_v4(std::vector<uint32_t> &program) {
  program.push_back(0x7E0A0304u);
}

inline void append_gfx1100_s_waitcnt_vmcnt_0(std::vector<uint32_t> &program) {
  program.push_back(0xBF8903F7u);
}

inline void append_gfx1100_s_waitcnt_vscnt_0(std::vector<uint32_t> &program) {
  program.push_back(0xBC7C0000u);
}

inline void append_gfx1100_s_waitcnt_vmcnt_sopk_0(std::vector<uint32_t> &program) {
  program.push_back(0xBCFC0000u);
}

inline void append_gfx1100_s_waitcnt_vmcnt_sopk_1(std::vector<uint32_t> &program) {
  program.push_back(0xBCFC0001u);
}

inline void append_gfx1100_s_waitcnt_expcnt_sopk_0(std::vector<uint32_t> &program) {
  program.push_back(0xBD7C0000u);
}

inline void append_gfx1100_s_waitcnt_lgkmcnt_sopk_0(std::vector<uint32_t> &program) {
  program.push_back(0xBDFC0000u);
}

inline void append_gfx1100_global_load_b32_v0_v8_s0(std::vector<uint32_t> &program) {
  program.push_back(0xDC520000u);
  program.push_back(0x00000008u);
}

inline void append_gfx1100_global_load_b32_v2_v8_s0(std::vector<uint32_t> &program) {
  program.push_back(0xDC520000u);
  program.push_back(0x02000008u);
}

inline void append_gfx1150_global_load_b32(std::vector<uint32_t> &program, uint8_t vdst) {
  program.push_back(0xDC520000u);
  program.push_back((static_cast<uint32_t>(vdst) << 24u) | 0x00000008u);
}

inline void append_gfx1100_s_load_b32_s4_s0(std::vector<uint32_t> &program) {
  program.push_back(0xF4000100u);
  program.push_back(0xF8000000u);
}

inline void append_gfx1100_s_mov_b32_s8_s4(std::vector<uint32_t> &program) {
  program.push_back(0xBE880004u);
}

inline void append_gfx1100_v_add_co_u32_v0_s1_s4_v0(std::vector<uint32_t> &program) {
  program.push_back(0xD7000100u);
  program.push_back(0x02020004u);
}

inline void append_gfx1100_v_add_co_ci_u32_v2_null_s25_0_s1(std::vector<uint32_t> &program) {
  program.push_back(0xD5207C02u);
  program.push_back(0x00050019u);
}

inline void append_gfx1100_v_mov_b32_v1_v0(std::vector<uint32_t> &program) {
  program.push_back(0x7E020300u);
}

inline void append_gfx1100_v_mov_b32_v3_v2(std::vector<uint32_t> &program) {
  program.push_back(0x7E060302u);
}

inline void append_gfx1150_ds_load_u8_d16_hi_v1_v1(std::vector<uint32_t> &program) {
  program.push_back(0xDA8C0000u);
  program.push_back(0x01000001u);
}

inline void append_gfx1150_ds_load_u8_d16_hi_v1_v6(std::vector<uint32_t> &program) {
  program.push_back(0xDA8C0000u);
  program.push_back(0x01000006u);
}

inline void append_gfx1150_ds_load_u8_d16_v1_v5_offset512(std::vector<uint32_t> &program) {
  program.push_back(0xDA880200u);
  program.push_back(0x01000005u);
}

inline void append_gfx1150_s_waitcnt_lgkmcnt_1(std::vector<uint32_t> &program) {
  program.push_back(0xBF89FC17u);
}

inline void append_gfx1150_global_store_d16_hi_b8_v2_v1(std::vector<uint32_t> &program) {
  program.push_back(0xDC920000u);
  program.push_back(0x007C0102u);
}

constexpr uint32_t kOverflowQueueSize = 40;
constexpr uint32_t kOverflowRequiredCount = kOverflowQueueSize - 1;
constexpr uint32_t kOverflowBaseVgpr = 32;
constexpr uint32_t kOverflowConsumerVgpr = 96;
constexpr uint32_t kOverflowKmcntBaseSgpr = 0;
constexpr uint32_t kOverflowKmcntSbase = 48;
constexpr uint32_t kOverflowKmcntConsumerSgpr = 80;

inline void append_s_loads(std::vector<uint32_t> &program, uint32_t count, uint32_t first_sdata,
                           uint32_t sbase) {
  for (uint32_t i = 0; i < count; ++i) {
    append_inst(program, s_load_b32(first_sdata + i, sbase));
  }
}

inline void expect_single_overflow_diagnostic(const WaitcheckReport &report,
                                              WaitCounterKind counter, WaitcheckAccessKind access,
                                              RegClass reg_class, uint32_t reg_index,
                                              uint32_t required_count = kOverflowRequiredCount) {
  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, counter);
  EXPECT_EQ(report.diagnostics[0].access, access);
  EXPECT_EQ(report.diagnostics[0].reg.cls, reg_class);
  EXPECT_EQ(report.diagnostics[0].reg.index, reg_index);
  EXPECT_EQ(report.diagnostics[0].required_count, required_count);
}

inline WaitcheckReport analyze_rdna1_workgroup_id_x(const std::vector<uint32_t> &code) {
  auto image = waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1010,
                                                    /*wave32=*/true, /*allocation_alias=*/false);
  Elf64_Ehdr header{};
  std::memcpy(&header, image.data(), sizeof(header));
  Elf64_Shdr rodata{};
  std::memcpy(&rodata, image.data() + header.e_shoff + 2 * sizeof(rodata), sizeof(rodata));
  const uint32_t group_segment_bytes = 256;
  const uint32_t rsrc2 = 1u << 7; // Workgroup ID X arrives in s0.
  std::memcpy(image.data() + rodata.sh_offset, &group_segment_bytes, sizeof(group_segment_bytes));
  std::memcpy(image.data() + rodata.sh_offset + 52, &rsrc2, sizeof(rsrc2));
  AmdGpuCodeObject object(image.data(), image.size());
  return analyze_rdna1_waitcnts_for_qualification(object);
}

} // namespace waitcheck_helpers
