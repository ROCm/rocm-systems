// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "compute_unit_test_util.h"
#include "decode_test_util.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/mem_state.h"
#include "rocjitsu/vm/amdgpu/cu/memory_pipeline.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/plugins/execution_plugin.h"
#include "rocjitsu/vm/plugins/execution_plugin_group.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <optional>
#include <set>
#include <tuple>
#include <vector>

namespace {
using namespace rocjitsu;
using namespace rocjitsu::amdgpu;
constexpr uint32_t kOffset = 0xff11u;

using Read = std::tuple<uint32_t, uint32_t, uint8_t, uint32_t>;
using ReadCallback = std::tuple<uint32_t, uint64_t, uint8_t>;

class SnapshotObserver final : public ExecutionPlugin {
public:
  explicit SnapshotObserver(const ComputeUnitCore &cu) : ExecutionPlugin("ds_snapshot"), cu_(cu) {}
  std::set<Read> reads;
  std::vector<ReadCallback> callbacks;
  void onAmdgpuReadVgprLanes(const Wavefront *wf, uint32_t reg, uint64_t lanes,
                             uint8_t bytes) override {
    callbacks.emplace_back(reg - wf->vgpr_alloc().base, lanes, bytes);
    while (lanes) {
      const uint32_t lane = std::countr_zero(lanes);
      lanes &= lanes - 1;
      reads.emplace(reg - wf->vgpr_alloc().base, lane, bytes, cu_.read_vgpr_storage(reg, lane));
    }
  }

private:
  const ComputeUnitCore &cu_;
};

struct SnapshotFixture {
  GpuMemory memory{"ds_snapshot_mem"};
  L2Cache l2{"ds_snapshot_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  Wavefront *wf = nullptr;
  rocjitsu::IsaFamily arch;
  uint32_t register_count;
  std::shared_ptr<ExecutionPluginGroup> group;
  SnapshotObserver *observer;
  explicit SnapshotFixture(uint32_t wave_size,
                           rocjitsu::IsaFamily target = rocjitsu::IsaFamily::Cdna4,
                           uint32_t registers = 512, uint32_t wave_slots = 1)
      : arch(target), register_count(registers) {
    ComputeUnitCore::Config config{};
    config.arch = arch;
    config.num_wf_slots = wave_slots;
    config.sgprs_per_wf = 104;
    config.vgprs_per_wf = register_count;
    config.lds_size_kb = 64;
    rocjitsu::test::initialize_compute_unit(cu, "ds_snapshot_cu", config, &memory, &l2);
    if (!cu) {
      return;
    }
    wf = cu->dispatch_wf(0, 0, 104, register_count, wave_size);
    group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    auto plugin = std::make_unique<SnapshotObserver>(*cu);
    observer = plugin.get();
    group->add(std::move(plugin));
  }
  static uint32_t word(uint32_t reg, uint32_t lane) {
    return (reg * 0x170109u) ^ (lane * 0x40203u);
  }
  void seed() {
    for (uint32_t reg = 0; reg < register_count; ++reg) {
      for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
        cu->write_vgpr(wf->vgpr_alloc().base + reg, lane, word(reg, lane));
      }
    }
  }
  std::unique_ptr<Instruction> issue(uint16_t opcode, uint8_t data, uint8_t address, bool acc) {
    const auto words = cdna4::build_ds(opcode, {.offset0 = kOffset & 0xff,
                                                .offset1 = kOffset >> 8,
                                                .acc = acc,
                                                .addr = address,
                                                .data0 = data});
    return issue_encoded(words);
  }
  template <size_t N>
  std::unique_ptr<Instruction> issue_encoded(const std::array<uint32_t, N> &words) {
    auto decoder = Decoder::create(arch);
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    if (inst) {
      EXPECT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
    }
    return inst;
  }
};

TEST(DsMemorySnapshotTest, Cdna2DualStoreUsesFirstDataAndClampsToWorkgroup) {
  SnapshotFixture fx(64, rocjitsu::IsaFamily::Cdna2);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_lds_base(128);
  fx.wf->set_lds_size(512);
  fx.wf->set_m0(UINT32_MAX);
  fx.wf->set_exec(3);
  fx.cu->write_vgpr(0, 0, 508);
  fx.cu->write_vgpr(0, 1, 512);
  for (unsigned lane : {0u, 1u}) {
    fx.cu->write_vgpr(1, lane, 0x11111111);
    fx.cu->write_vgpr(2, lane, 0x22222222);
  }
  fx.wf->lds().write32(640, 0xcccccccc);
  auto inst =
      fx.issue_encoded(cdna2::build_ds(cdna2::kDsWrite2B32, {.addr = 0, .data0 = 1, .data1 = 2}));
  ASSERT_NE(inst, nullptr);
  amdgpu::LocalMemPipeline pipeline;
  ASSERT_EQ(pipeline.issue(inst.release(), *fx.wf), amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(fx.wf->lds().read32(636), 0x11111111u);
  EXPECT_EQ(fx.wf->lds().read32(640), 0xccccccccu);
}
// Use each target's generated field layout and opcodes, including the renamed
// VDS stores, so the coverage checks decoder dispatch as well as the payload.
template <typename Fields, auto Build>
std::array<uint32_t, 2> encode_store(uint16_t opcode, uint8_t data, uint8_t address) {
  Fields fields{};
  fields.offset0 = kOffset & 0xff;
  fields.offset1 = kOffset >> 8;
  fields.addr = address;
  fields.data0 = data;
  return Build(opcode, fields);
}

struct StoreTarget {
  rocjitsu::IsaFamily arch;
  std::array<uint32_t, 2> wave_sizes;
  std::array<uint16_t, 4> opcodes;
  std::array<uint16_t, 4> subword_opcodes;
  std::array<uint32_t, 2> (*encode)(uint16_t, uint8_t, uint8_t);
  std::optional<uint16_t> addtid_opcode;
};

constexpr std::array kStoreTargets = {
    StoreTarget{
        rocjitsu::IsaFamily::Cdna1,
        {64, 0},
        {cdna1::kDsWriteB32Ds, cdna1::kDsWriteB64Ds, cdna1::kDsWriteB96Ds, cdna1::kDsWriteB128Ds},
        {cdna1::kDsWriteB8Ds, cdna1::kDsWriteB16Ds, cdna1::kDsWriteB8D16HiDs,
         cdna1::kDsWriteB16D16HiDs},
        encode_store<cdna1::DsBuilderFields, cdna1::build_ds>,
        cdna1::kDsWriteAddtidB32Ds},
    StoreTarget{
        rocjitsu::IsaFamily::Cdna2,
        {64, 0},
        {cdna2::kDsWriteB32Ds, cdna2::kDsWriteB64Ds, cdna2::kDsWriteB96Ds, cdna2::kDsWriteB128Ds},
        {cdna2::kDsWriteB8Ds, cdna2::kDsWriteB16Ds, cdna2::kDsWriteB8D16HiDs,
         cdna2::kDsWriteB16D16HiDs},
        encode_store<cdna2::DsBuilderFields, cdna2::build_ds>,
        cdna2::kDsWriteAddtidB32Ds},
    StoreTarget{
        rocjitsu::IsaFamily::Cdna3,
        {64, 0},
        {cdna3::kDsWriteB32Ds, cdna3::kDsWriteB64Ds, cdna3::kDsWriteB96Ds, cdna3::kDsWriteB128Ds},
        {cdna3::kDsWriteB8Ds, cdna3::kDsWriteB16Ds, cdna3::kDsWriteB8D16HiDs,
         cdna3::kDsWriteB16D16HiDs},
        encode_store<cdna3::DsBuilderFields, cdna3::build_ds>,
        cdna3::kDsWriteAddtidB32Ds},
    StoreTarget{
        rocjitsu::IsaFamily::Cdna4,
        {64, 0},
        {cdna4::kDsWriteB32Ds, cdna4::kDsWriteB64Ds, cdna4::kDsWriteB96Ds, cdna4::kDsWriteB128Ds},
        {cdna4::kDsWriteB8Ds, cdna4::kDsWriteB16Ds, cdna4::kDsWriteB8D16HiDs,
         cdna4::kDsWriteB16D16HiDs},
        encode_store<cdna4::DsBuilderFields, cdna4::build_ds>,
        cdna4::kDsWriteAddtidB32Ds},
    StoreTarget{rocjitsu::IsaFamily::Cdna5,
                {32, 0},
                {cdna5::kDsStoreB32Vds, cdna5::kDsStoreB64Vds, cdna5::kDsStoreB96Vds,
                 cdna5::kDsStoreB128Vds},
                {cdna5::kDsStoreB8Vds, cdna5::kDsStoreB16Vds, cdna5::kDsStoreB8D16HiVds,
                 cdna5::kDsStoreB16D16HiVds},
                encode_store<cdna5::VdsBuilderFields, cdna5::build_vds>,
                std::nullopt},
    StoreTarget{
        rocjitsu::IsaFamily::Rdna1,
        {32, 64},
        {rdna1::kDsWriteB32Ds, rdna1::kDsWriteB64Ds, rdna1::kDsWriteB96Ds, rdna1::kDsWriteB128Ds},
        {rdna1::kDsWriteB8Ds, rdna1::kDsWriteB16Ds, rdna1::kDsWriteB8D16HiDs,
         rdna1::kDsWriteB16D16HiDs},
        encode_store<rdna1::DsBuilderFields, rdna1::build_ds>,
        rdna1::kDsWriteAddtidB32Ds},
    StoreTarget{
        rocjitsu::IsaFamily::Rdna2,
        {32, 64},
        {rdna2::kDsWriteB32Ds, rdna2::kDsWriteB64Ds, rdna2::kDsWriteB96Ds, rdna2::kDsWriteB128Ds},
        {rdna2::kDsWriteB8Ds, rdna2::kDsWriteB16Ds, rdna2::kDsWriteB8D16HiDs,
         rdna2::kDsWriteB16D16HiDs},
        encode_store<rdna2::DsBuilderFields, rdna2::build_ds>,
        rdna2::kDsWriteAddtidB32Ds},
    StoreTarget{
        rocjitsu::IsaFamily::Rdna3,
        {32, 64},
        {rdna3::kDsStoreB32Ds, rdna3::kDsStoreB64Ds, rdna3::kDsStoreB96Ds, rdna3::kDsStoreB128Ds},
        {rdna3::kDsStoreB8Ds, rdna3::kDsStoreB16Ds, rdna3::kDsStoreB8D16HiDs,
         rdna3::kDsStoreB16D16HiDs},
        encode_store<rdna3::DsBuilderFields, rdna3::build_ds>,
        rdna3::kDsStoreAddtidB32Ds},
    StoreTarget{rocjitsu::IsaFamily::Rdna3_5,
                {32, 64},
                {rdna3_5::kDsStoreB32Ds, rdna3_5::kDsStoreB64Ds, rdna3_5::kDsStoreB96Ds,
                 rdna3_5::kDsStoreB128Ds},
                {rdna3_5::kDsStoreB8Ds, rdna3_5::kDsStoreB16Ds, rdna3_5::kDsStoreB8D16HiDs,
                 rdna3_5::kDsStoreB16D16HiDs},
                encode_store<rdna3_5::DsBuilderFields, rdna3_5::build_ds>,
                rdna3_5::kDsStoreAddtidB32Ds},
    StoreTarget{rocjitsu::IsaFamily::Rdna4,
                {32, 64},
                {rdna4::kDsStoreB32Vds, rdna4::kDsStoreB64Vds, rdna4::kDsStoreB96Vds,
                 rdna4::kDsStoreB128Vds},
                {rdna4::kDsStoreB8Vds, rdna4::kDsStoreB16Vds, rdna4::kDsStoreB8D16HiVds,
                 rdna4::kDsStoreB16D16HiVds},
                encode_store<rdna4::VdsBuilderFields, rdna4::build_vds>,
                rdna4::kDsStoreAddtidB32Vds},
};

TEST(DsMemorySnapshot, Cdna1Src2UsesLdsAtIssueAndSignedDwordOffsets) {
  SnapshotFixture fx(64, rocjitsu::IsaFamily::Cdna1, 32);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_m0(UINT32_MAX);
  fx.wf->set_lds_base(512);
  fx.wf->set_lds_size(512);
  fx.wf->set_exec(1);
  auto &lds = fx.wf->lds();
  LocalMemPipeline pipeline;
  // All 31 DS_SRC2 operations. Initial A=6, B=2 also represent positive
  // subnormal floats; the denormal-preserving mode makes FP ADD bit-exact.
  fx.wf->set_fp_denorm_mode(15);
  struct Case {
    uint16_t op;
    uint32_t result;
  };
  constexpr Case cases[] = {
      {128, 8}, {129, 4}, {130, -4u}, {131, 0}, {132, 2}, {133, 2}, {134, 6}, {135, 2},
      {136, 6}, {137, 2}, {138, 6},   {139, 4}, {141, 2}, {146, 2}, {147, 6}, {149, 8},
      {192, 8}, {193, 4}, {194, -4u}, {195, 0}, {196, 2}, {197, 2}, {198, 6}, {199, 2},
      {200, 6}, {201, 2}, {202, 6},   {203, 4}, {205, 2}, {210, 2}, {211, 6}};
  auto other = Decoder::create(rocjitsu::IsaFamily::Cdna2);
  for (auto [op, result] : cases) {
    SCOPED_TRACE(op);
    const bool wide = op >= 192;
    for (bool indirect : {false, true}) {
      // Either signed immediate -2 or signed VGPR offset -2. The second
      // location precedes the destination by 8 bytes for both data widths.
      const auto words =
          cdna1::build_ds(op, {.offset0 = static_cast<uint8_t>(indirect ? 0 : 0xfe),
                               .offset1 = static_cast<uint8_t>(indirect ? 0x80 : 0x7f),
                               .addr = 1});
      EXPECT_TRUE(other->decode(words.data()).failed());
      fx.cu->write_vgpr(fx.wf->vgpr_alloc().base + 1, 0, indirect ? (0x7ffeu << 17) | 16 : 16);
      auto inst = fx.issue_encoded(words);
      ASSERT_NE(inst, nullptr);
      ASSERT_NE(inst->data(), nullptr);
      // Source and destination become visible after instruction preparation.
      lds.write64(528, 6);
      lds.write64(520, 2);
      ASSERT_EQ(pipeline.issue(inst.release(), *fx.wf), VmAccessOutcome::Complete);
      const uint64_t expected = (wide && op == 194) ? uint64_t{0} - 4 : result;
      EXPECT_EQ(wide ? lds.read64(528) : lds.read32(528), expected);
      EXPECT_EQ(lds.read64(520), 2u);
    }
  }
}

TEST(DsMemorySnapshot, CdnaWideDsChecksTheWholeTransferAtTheWorkgroupBoundary) {
  constexpr uint32_t lds_base = 512;
  constexpr uint32_t lds_size = 1536; // A whole number of B96 and B128 transfers.
  constexpr uint32_t guard = 0xfeedface;
  for (auto arch : {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                    rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SnapshotFixture fx(64, arch, 32);
    ASSERT_NE(fx.wf, nullptr);
    fx.wf->set_lds_base(lds_base);
    fx.wf->set_lds_size(lds_size);
    fx.wf->set_m0(UINT32_MAX);
    fx.wf->set_exec(1);
    const auto base = fx.wf->vgpr_alloc().base;
    auto &lds = fx.wf->lds();
    LocalMemPipeline pipe;
    auto issue = [&](auto words) {
      auto inst = fx.issue_encoded(words);
      ASSERT_NE(inst, nullptr);
      ASSERT_EQ(pipe.issue(inst.release(), *fx.wf), VmAccessOutcome::Complete);
    };
    for (uint32_t width : {3u, 4u}) {
      // The B96 and B128 DS encodings are shared across these four targets.
      const auto write = cdna4::build_ds(width == 3 ? cdna4::kDsWriteB96Ds : cdna4::kDsWriteB128Ds,
                                         {.addr = 0, .data0 = 4});
      const auto read = cdna4::build_ds(width == 3 ? cdna4::kDsReadB96Ds : cdna4::kDsReadB128Ds,
                                        {.addr = 0, .vdst = 8});
      for (uint32_t offset : {lds_size - 4 * width, lds_size - 4}) {
        SCOPED_TRACE(testing::Message()
                     << "arch=" << arch << " dwords=" << width << " offset=" << offset);
        const bool in_bounds = offset + 4 * width <= lds_size;
        fx.cu->write_vgpr(base, 0, offset);
        for (uint32_t i = 0; i < width; ++i) {
          fx.cu->write_vgpr(base + 4 + i, 0, i + 1);
          fx.cu->write_vgpr(base + 8 + i, 0, guard);
          lds.write32(lds_base + offset + 4 * i, guard);
        }
        ASSERT_NO_FATAL_FAILURE(issue(write));
        ASSERT_NO_FATAL_FAILURE(issue(read));
        for (uint32_t i = 0; i < width; ++i) {
          EXPECT_EQ(lds.read32(lds_base + offset + 4 * i), in_bounds ? i + 1 : guard);
          EXPECT_EQ(fx.cu->read_vgpr(base + 8 + i, 0), in_bounds ? i + 1 : 0u);
        }
      }
    }
  }
}

TEST(DsMemorySnapshot, Cdna1Src2OutOfRangeReadContributesZeroToValidDestination) {
  SnapshotFixture fx(64, rocjitsu::IsaFamily::Cdna1, 32);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_m0(UINT32_MAX);
  fx.wf->set_exec(3);
  fx.wf->set_lds_base(512);
  fx.wf->set_lds_size(512);
  auto &lds = fx.wf->lds();
  LocalMemPipeline pipeline;
  for (bool wide : {false, true}) {
    const unsigned bytes = wide ? 8 : 4;
    for (bool below : {false, true}) {
      const uint32_t first = below ? 0 : 512 - bytes;
      const uint32_t second = 256;
      const int displacement = below ? -2 : 2;
      const uint16_t imm = static_cast<uint16_t>(displacement) & 0x7fff;
      fx.cu->write_vgpr(fx.wf->vgpr_alloc().base + 1, 0, first);
      fx.cu->write_vgpr(fx.wf->vgpr_alloc().base + 1, 1, second);
      if (wide) {
        lds.write64(512 + first, 9);
      } else {
        lds.write32(512 + first, 9);
      }
      lds.write64(512 + second, 9);
      lds.write64(512 + second + displacement * 4, 5);
      auto inst = fx.issue_encoded(
          cdna1::build_ds(wide ? 205 : 141, {.offset0 = static_cast<uint8_t>(imm),
                                             .offset1 = static_cast<uint8_t>(imm >> 8),
                                             .addr = 1}));
      ASSERT_NE(inst, nullptr);
      const auto &state = *inst->data_as<VectorMemState>();
      EXPECT_EQ(state.lane_mask, 3u);
      EXPECT_EQ(state.ds2_oob_lane_mask, 1u);
      ASSERT_EQ(pipeline.issue(inst.release(), *fx.wf), VmAccessOutcome::Complete);
      EXPECT_EQ(wide ? lds.read64(512 + first) : lds.read32(512 + first), 0u);
      EXPECT_EQ(wide ? lds.read64(512 + second) : lds.read32(512 + second), 5u);
    }
    // A is outside the workgroup. A valid secondary read cannot change the neighboring group.
    fx.wf->set_exec(1);
    fx.cu->write_vgpr(fx.wf->vgpr_alloc().base + 1, 0, 512);
    lds.write64(1024, 0x12345);
    lds.write64(1016, 7);
    auto invalid_dst = fx.issue_encoded(
        cdna1::build_ds(wide ? 205 : 141, {.offset0 = 0xfe, .offset1 = 0x7f, .addr = 1}));
    ASSERT_NE(invalid_dst, nullptr);
    EXPECT_EQ(invalid_dst->data_as<VectorMemState>()->lane_mask, 0u);
    ASSERT_EQ(pipeline.issue(invalid_dst.release(), *fx.wf), VmAccessOutcome::Complete);
    EXPECT_EQ(lds.read64(1024), 0x12345u);
    fx.wf->set_exec(3);
  }
}

TEST(DsMemorySnapshot, Cdna1Src2ClampsEachAddressToM0AndTheAllocation) {
  SnapshotFixture fx(64, rocjitsu::IsaFamily::Cdna1, 32);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_lds_base(512);
  fx.wf->set_lds_size(512);
  fx.wf->set_exec(1);
  fx.cu->write_vgpr(fx.wf->vgpr_alloc().base + 1, 0, 32);
  LocalMemPipeline pipeline;
  auto &lds = fx.wf->lds();
  struct Case {
    uint32_t m0;
    int displacement;
    uint32_t expected;
  };
  for (const auto &[m0, displacement, expected] : std::array<Case, 5>{
           {{32, -1, 7}, {36, -1, 3}, {UINT32_MAX, -1, 3}, {36, 1, 0}, {40, 1, 5}}}) {
    fx.wf->set_m0(m0);
    lds.write32(512 + 28, 3);
    lds.write32(512 + 32, 7);
    lds.write32(512 + 36, 5);
    const uint16_t imm = static_cast<uint16_t>(displacement) & 0x7fff;
    auto inst = fx.issue_encoded(cdna1::build_ds(141, // DS_WRITE_SRC2_B32
                                                 {.offset0 = static_cast<uint8_t>(imm),
                                                  .offset1 = static_cast<uint8_t>(imm >> 8),
                                                  .addr = 1}));
    ASSERT_NE(inst, nullptr);
    ASSERT_EQ(pipeline.issue(inst.release(), *fx.wf), VmAccessOutcome::Complete);
    EXPECT_EQ(lds.read32(512 + 32), expected);
  }
}

TEST(DsMemorySnapshot, Cdna1Src2UnallocatedAddrReadsVgpr0) {
  SnapshotFixture fx(64, rocjitsu::IsaFamily::Cdna1, 32);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_m0(UINT32_MAX);
  fx.wf->set_exec(1);
  fx.wf->set_lds_base(512);
  fx.wf->set_lds_size(512);
  auto &lds = fx.wf->lds();
  fx.cu->write_vgpr(fx.wf->vgpr_alloc().base, 0, 32);
  lds.write32(512, 7);
  lds.write32(516, 3);
  lds.write32(544, 100);
  lds.write32(548, 5);
  auto inst = fx.issue_encoded(cdna1::build_ds(cdna1::kDsAddSrc2U32, {.offset0 = 1, .addr = 40}));
  ASSERT_NE(inst, nullptr);
  LocalMemPipeline pipeline;
  ASSERT_EQ(pipeline.issue(inst.release(), *fx.wf), VmAccessOutcome::Complete);
  EXPECT_EQ(lds.read32(512), 7u);
  EXPECT_EQ(lds.read32(544), 105u);
}

TEST(DsMemorySnapshot, Cdna1ExchangeNullifiesBothAddressesForUnallocatedSecondResult) {
  SnapshotFixture fx(64, rocjitsu::IsaFamily::Cdna1, 32);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_exec(1);
  fx.wf->set_lds_base(512);
  fx.wf->set_lds_size(512);
  const auto base = fx.wf->vgpr_alloc().base;
  fx.cu->write_vgpr(base, 0, 32);
  fx.cu->write_vgpr(base + 1, 0, 16);
  fx.cu->write_vgpr(base + 2, 0, 24);
  auto &lds = fx.wf->lds();
  LocalMemPipeline pipeline;
  for (auto vdst : {30, 31}) {
    lds.write32(544, 100);
    lds.write32(548, 200);
    fx.cu->write_vgpr(base + 31, 0, 300);
    auto inst = fx.issue_encoded(cdna1::build_ds(
        cdna1::kDsWrxchg2RtnB32,
        {.offset1 = 1, .addr = 0, .data0 = 1, .data1 = 2, .vdst = static_cast<uint8_t>(vdst)}));
    ASSERT_NE(inst, nullptr);
    ASSERT_EQ(pipeline.issue(inst.release(), *fx.wf), VmAccessOutcome::Complete);
    EXPECT_EQ(lds.read32(544), vdst == 30 ? 16u : 100u);
    EXPECT_EQ(lds.read32(548), vdst == 30 ? 24u : 200u);
    EXPECT_EQ(fx.cu->read_vgpr(base + 31, 0), vdst == 30 ? 200u : 300u);
  }
}

TEST(DsMemorySnapshot, Cdna1DualAddressUsesData0ForEqualOffsetsAndRespectsAllocation) {
  SnapshotFixture fx(64, rocjitsu::IsaFamily::Cdna1, 32);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_lds_base(512);
  fx.wf->set_lds_size(512);
  fx.wf->set_exec(1);
  auto &lds = fx.wf->lds();
  const auto base = fx.wf->vgpr_alloc().base;
  fx.cu->write_vgpr(base + 1, 0, 508);
  fx.cu->write_vgpr(base + 2, 0, 11);
  fx.cu->write_vgpr(base + 3, 0, 22);
  LocalMemPipeline pipeline;
  for (unsigned offset : {0u, 1u}) {
    lds.write32(1020, 0);
    lds.write32(1024, 88);
    auto inst = fx.issue_encoded(cdna1::build_ds(
        cdna1::kDsWrite2B32,
        {.offset1 = static_cast<uint8_t>(offset), .addr = 1, .data0 = 2, .data1 = 3}));
    ASSERT_NE(inst, nullptr);
    ASSERT_EQ(pipeline.issue(inst.release(), *fx.wf), VmAccessOutcome::Complete);
    EXPECT_EQ(lds.read32(1020), 11u);
    EXPECT_EQ(lds.read32(1024), 88u);
  }
}

TEST(DsMemorySnapshot, Cdna4DualOffsetsRespectAllocationAndCoincidentAddresses) {
  SnapshotFixture fx(64, rocjitsu::IsaFamily::Cdna4, 32);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_exec(1);
  fx.wf->set_lds_base(512);
  fx.wf->set_lds_size(512);
  fx.wf->set_m0(UINT32_MAX);
  const auto base = fx.wf->vgpr_alloc().base;
  fx.cu->write_vgpr(base, 0, 508);
  fx.cu->write_vgpr(base + 1, 0, 17);
  fx.cu->write_vgpr(base + 2, 0, 29);
  LocalMemPipeline pipe;
  auto write = [&](uint8_t first, uint8_t second) {
    auto inst = fx.issue_encoded(
        cdna4::build_ds(cdna4::kDsWrite2B32,
                        {.offset0 = first, .offset1 = second, .addr = 0, .data0 = 1, .data1 = 2}));
    ASSERT_NE(inst, nullptr);
    ASSERT_EQ(pipe.issue(inst.release(), *fx.wf), VmAccessOutcome::Complete);
  };
  fx.wf->lds().write32(1024, 99);
  ASSERT_NO_FATAL_FAILURE(write(0, 0));
  EXPECT_EQ(fx.wf->lds().read32(1020), 17u);
  ASSERT_NO_FATAL_FAILURE(write(1, 0));
  EXPECT_EQ(fx.wf->lds().read32(1020), 29u);
  EXPECT_EQ(fx.wf->lds().read32(1024), 99u);
  ASSERT_NO_FATAL_FAILURE(write(0, 1));
  EXPECT_EQ(fx.wf->lds().read32(1020), 17u);
  EXPECT_EQ(fx.wf->lds().read32(1024), 99u);
  auto read = fx.issue_encoded(
      cdna4::build_ds(cdna4::kDsRead2B32, {.offset0 = 1, .offset1 = 0, .addr = 0, .vdst = 4}));
  ASSERT_NE(read, nullptr);
  ASSERT_EQ(pipe.issue(read.release(), *fx.wf), VmAccessOutcome::Complete);
  EXPECT_EQ(fx.cu->read_vgpr(base + 4, 0), 0u);
  EXPECT_EQ(fx.cu->read_vgpr(base + 5, 0), 17u);
  auto exchange = fx.issue_encoded(
      cdna4::build_ds(cdna4::kDsWrxchg2RtnB32, {.addr = 0, .data0 = 2, .data1 = 1, .vdst = 4}));
  ASSERT_NE(exchange, nullptr);
  ASSERT_EQ(pipe.issue(exchange.release(), *fx.wf), VmAccessOutcome::Complete);
  EXPECT_EQ(fx.wf->lds().read32(1020), 29u);
  EXPECT_EQ(fx.cu->read_vgpr(base + 4, 0), 17u);
  EXPECT_EQ(fx.cu->read_vgpr(base + 5, 0), 17u);
}

TEST(DsMemorySnapshot, Cdna5FullWaveLoadsPreserveBankedAliasAndWaitEffects) {
  constexpr uint64_t pc = 0x1000;
  constexpr uint32_t lds_base = 128;
  for (uint16_t op : {cdna5::kDsLoadB32Vds, cdna5::kDsLoadB64Vds, cdna5::kDsLoadB128Vds}) {
    SnapshotFixture fx(32, rocjitsu::IsaFamily::Cdna5);
    ASSERT_NE(fx.wf, nullptr);
    const uint32_t count = op == cdna5::kDsLoadB32Vds ? 1 : op == cdna5::kDsLoadB64Vds ? 2 : 4;
    const auto words = cdna5::build_vds(
        op, {.offset0 = kOffset & 0xff, .offset1 = kOffset >> 8, .addr = 4, .vdst = 4});
    fx.memory.write32(pc, words[0]);
    fx.memory.write32(pc + 4, words[1]);
    fx.wf->set_lds_base(lds_base);
    fx.wf->ensure_memory_wait_scoreboard();
    fx.wf->set_vgpr_msb_mode(0x41); // SRC0 and DST both start at v260.
    const auto reg = fx.wf->vgpr_alloc().base + 260;
    for (bool observed : {false, true}) {
      fx.cu->set_plugin_group(observed ? fx.group : nullptr);
      // Change EXEC and the LDS extent between issues of the same decoded load.
      for (const auto &[exec, clipped] :
           {std::tuple{UINT32_MAX, false}, std::tuple{0x80010001u, false},
            std::tuple{UINT32_MAX, true}}) {
        SCOPED_TRACE(testing::Message() << op << " observed=" << observed << " clipped=" << clipped
                                        << " exec=" << exec);
        fx.wf->set_exec(exec);
        fx.wf->pc = pc;
        fx.wf->set_lds_size(clipped ? 31 * 16 + 4 * (count - 1) : 512);
        fx.wf->arm_setreg_vgpr_msb_hazard();
        for (uint32_t lane = 0; lane < 32; ++lane) {
          const uint32_t offset = (31 - lane) * 16;
          fx.cu->write_vgpr(reg, lane, offset - kOffset);
          for (uint32_t word = 0; word < count; ++word) {
            fx.wf->lds().write32(lds_base + offset + 4 * word, fx.word(word + 1, lane));
            if (word)
              fx.cu->write_vgpr(reg + word, lane, UINT32_MAX);
          }
        }
        fx.observer->callbacks.clear();
        fx.cu->step();
        ASSERT_EQ(fx.wf->pc, pc + 8);
        EXPECT_FALSE(fx.wf->setreg_vgpr_msb_hazard());
        EXPECT_TRUE(fx.wf->wait_counters().empty());
        auto *scoreboard = fx.wf->memory_wait_scoreboard();
        ASSERT_NE(scoreboard, nullptr);
        EXPECT_EQ(scoreboard->outstanding(WaitCounterKind::Ds), 1u);
        scoreboard->wait(WaitCounterKind::Ds, 0);
        EXPECT_EQ(fx.observer->callbacks.size(), observed ? 1u : 0u);
        for (uint32_t lane = 0; lane < 32; ++lane) {
          for (uint32_t word = 0; word < count; ++word) {
            const bool outside = clipped && lane == 0 && word == count - 1;
            const uint32_t result = outside ? 0 : fx.word(word + 1, lane);
            const uint32_t old = word ? UINT32_MAX : (31 - lane) * 16 - kOffset;
            EXPECT_EQ(fx.cu->read_vgpr_storage(reg + word, lane),
                      (exec & (1u << lane)) ? result : old);
          }
        }
      }
    }
  }
}

TEST(DsMemorySnapshot, Cdna5DenseLoadChecksTheAllocationInANonzeroWaveSlot) {
  SnapshotFixture fx(32, rocjitsu::IsaFamily::Cdna5, 512, 2);
  ASSERT_NE(fx.wf, nullptr);
  auto *wf = fx.cu->dispatch_wf(1, 0, 104, 320, 32);
  ASSERT_NE(wf, nullptr);
  fx.wf->halt();
  ASSERT_NE(wf->vgpr_alloc().base, 0u);
  ASSERT_EQ(wf->vgpr_alloc().count, 320u);
  wf->set_exec(UINT32_MAX);
  wf->set_vgpr_msb_mode(0x41);
  wf->set_lds_size(16);
  auto &wait = wf->ensure_memory_wait_scoreboard();
  wf->lds().write32(8, 0xabcdef01u);
  wf->lds().write32(12, 0x12345678u);
  // v319 is both the address and part of the destination. Only the second
  // tuple fits the wave allocation, though both fit the physical block.
  for (uint8_t dst : {uint8_t{61}, uint8_t{60}}) {
    const auto words = cdna5::build_vds(cdna5::kDsLoadB128Vds, {.addr = 63, .vdst = dst});
    const uint64_t pc = 0x1000 + 64 * dst;
    fx.memory.write32(pc, words[0]);
    fx.memory.write32(pc + 4, words[1]);
    wf->pc = pc;
    fx.cu->step();
    ASSERT_EQ(wf->pc, pc + 8);
    wait.wait(WaitCounterKind::Ds, 0);
    EXPECT_EQ(fx.cu->read_vgpr_storage(wf->vgpr_alloc().base + 319, 31),
              dst == 60 ? 0x12345678u : 0u);
  }
}

TEST(DsMemorySnapshot, Cdna5DenseUnalignedLoadsSnapshotAliasedAddressesBeforeWriteback) {
  SnapshotFixture fx(32, rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(fx.wf, nullptr);
  constexpr uint32_t base = 128;
  constexpr uint32_t stride = 17;
  const auto words = cdna5::build_vds(cdna5::kDsLoadB128Vds, {.offset0 = 1, .addr = 5, .vdst = 4});
  constexpr uint64_t pc = 0x1000;
  fx.memory.write32(pc, words[0]);
  fx.memory.write32(pc + 4, words[1]);
  fx.wf->set_exec(UINT32_MAX);
  fx.wf->ensure_memory_wait_scoreboard();
  fx.wf->set_lds_base(base);
  fx.wf->set_lds_size(8192);
  const uint32_t reg = fx.wf->vgpr_alloc().base + 4;
  for (uint32_t lane = 0; lane < 32; ++lane) {
    fx.cu->write_vgpr(reg + 1, lane, lane * stride);
    for (uint32_t r = 0; r < 4; ++r)
      fx.wf->lds().write32(base + 1 + lane * stride + r * 4, fx.word(r + 1, lane));
  }

  auto &lds = fx.wf->lds();
  const auto boundary = static_cast<uint32_t>(lds.materialized_size_bytes());
  ASSERT_LT(boundary, fx.wf->lds_size());
  ASSERT_GT(boundary, base + 32 * stride + 16u);
  // One payload crosses the materialized prefix in the last byte. Fill the
  // prefix word to distinguish implicit trailing zeros from a skipped lane.
  lds.write32(boundary - 4, UINT32_MAX);
  for (bool crosses : {true, false}) {
    for (uint32_t lane = 0; lane < 32; ++lane) {
      fx.cu->write_vgpr(reg + 1, lane,
                        crosses && lane == 19 ? boundary - base - 16 : lane * stride);
    }
    fx.wf->pc = pc;
    fx.cu->step();
    ASSERT_EQ(fx.wf->pc, pc + 8);
    EXPECT_EQ(lds.materialized_size_bytes(), boundary);
    auto *wait = fx.wf->memory_wait_scoreboard();
    ASSERT_NE(wait, nullptr);
    EXPECT_EQ(wait->outstanding(WaitCounterKind::Ds), 1u);
    wait->wait(WaitCounterKind::Ds, 0);
    for (uint32_t lane = 0; lane < 32; ++lane) {
      for (uint32_t r = 0; r < 4; ++r) {
        const uint32_t partial = r == 2 ? 0xff000000u : r == 3 ? 0x00ffffffu : 0;
        EXPECT_EQ(fx.cu->read_vgpr_storage(reg + r, lane),
                  crosses && lane == 19 ? partial : fx.word(r + 1, lane));
      }
    }
  }
}

TEST(DsMemorySnapshot, FullWaveLoadAtCapacityRetiresOldestAddressProducer) {
  using rocjitsu::IsaFamily;
  for (const auto arch : {IsaFamily::Cdna4, IsaFamily::Rdna3, IsaFamily::Cdna5}) {
    const auto size = arch == IsaFamily::Cdna5 ? 32u : 64u;
    const uint8_t capacity = arch == IsaFamily::Cdna4 ? 15 : 63;
    SnapshotFixture fx(size, arch, 128);
    ASSERT_NE(fx.wf, nullptr);
    fx.wf->set_exec(UINT64_MAX);
    fx.wf->set_lds_size(8);
    fx.wf->lds().write32(0, 4);
    fx.wf->lds().write32(4, 7);
    // The instruction after the queue fills consumes the oldest result.
    constexpr uint64_t pc = 0x1000;
    for (uint8_t i = 0; i <= capacity; ++i) {
      const uint8_t addr = i == capacity ? 4 : 0;
      const auto dst = static_cast<uint8_t>(4 + i);
      const auto words = arch == IsaFamily::Cdna4
                             ? cdna4::build_ds(cdna4::kDsReadB32Ds, {.addr = addr, .vdst = dst})
                             : cdna5::build_vds(cdna5::kDsLoadB32Vds, {.addr = addr, .vdst = dst});
      fx.memory.write32(pc + 8 * i, words[0]);
      fx.memory.write32(pc + 8 * i + 4, words[1]);
    }
    const auto base = fx.wf->vgpr_alloc().base;
    for (uint32_t lane = 0; lane < size; ++lane)
      fx.cu->write_vgpr(base, lane, 0);
    fx.wf->pc = pc;
    for (unsigned i = 0; i <= capacity; ++i)
      fx.cu->step();
    ASSERT_EQ(fx.wf->pc, pc + (capacity + 1) * 8);
    EXPECT_TRUE(fx.wf->wait_counters().empty());
    EXPECT_EQ(fx.cu->memory_wait_diagnostic_count(), 0u);
    auto *wait = fx.wf->memory_wait_scoreboard();
    ASSERT_NE(wait, nullptr);
    EXPECT_EQ(wait->outstanding(WaitCounterKind::Ds), capacity);
    for (uint32_t lane = 0; lane < size; ++lane)
      EXPECT_EQ(fx.cu->read_vgpr_storage(base + 4 + capacity, lane), 7u);
  }
}

TEST(DsMemorySnapshot, DwordLoadsWrapOffsetsBeforeRelocation) {
  // These three opcodes are shared across DS and VDS. Address v0 overlaps
  // the first result word. The last lane reads first after wrapping the offset.
  constexpr std::array opcodes = {cdna5::kDsLoadB32Vds, cdna5::kDsLoadB64Vds,
                                  cdna5::kDsLoadB128Vds};
  for (const auto &target : kStoreTargets) {
    if (target.arch == rocjitsu::IsaFamily::Rdna1 || target.arch == rocjitsu::IsaFamily::Rdna2)
      continue;
    for (const uint32_t size : target.wave_sizes) {
      if (!size)
        continue;
      SCOPED_TRACE(testing::Message() << static_cast<int>(target.arch) << " wave " << size);
      SnapshotFixture fx(size, target.arch, 32);
      ASSERT_NE(fx.wf, nullptr);
      auto &wf = *fx.wf;
      // Targets other than CDNA5 ignore the CDNA5 selector fields.
      if (target.arch != rocjitsu::IsaFamily::Cdna5)
        wf.set_vgpr_msb_mode(0x41);
      wf.set_lds_base(128);
      wf.set_lds_size(1024);
      wf.set_exec(UINT64_MAX);
      wf.set_m0(UINT32_MAX);
      const uint32_t base = wf.vgpr_alloc().base;
      auto &state = wf.ensure_memory_wait_scoreboard();
      wf.pc = 0x1000;
      auto cursor = wf.pc;
      for (auto opcode : opcodes) {
        for (auto word : target.encode(opcode, 0, 0)) {
          fx.memory.write32(cursor, word);
          cursor += 4;
        }
      }
      for (uint32_t index = 0; index < opcodes.size(); ++index) {
        const auto count = static_cast<uint8_t>(1u << index);
        SCOPED_TRACE(index);
        const auto pc = wf.pc;
        for (uint32_t lane = 0; lane < size; ++lane) {
          const uint32_t offset = 16 * (size - 1 - lane);
          fx.cu->write_vgpr(base, lane, offset - kOffset);
          for (uint32_t i = 0; i < count; ++i)
            wf.lds().write32(wf.lds_base() + offset + 4 * i, fx.word(count + i, lane));
        }
        fx.cu->step();
        ASSERT_EQ(wf.pc, pc + 8);
        EXPECT_EQ(state.outstanding(WaitCounterKind::Ds), 1u);
        ASSERT_EQ(state.events().size(), 1u);
        EXPECT_EQ(state.events().front().reg, (RegisterRef{RegClass::VGPR, 0, count}));
        EXPECT_EQ(state.events().front().lanes, wf.exec());
        EXPECT_EQ(state.events().front().pc, pc);
        EXPECT_TRUE(wf.wait_counters().empty());
        for (uint32_t lane = 0; lane < size; ++lane)
          for (uint32_t i = 0; i < count; ++i)
            EXPECT_EQ(fx.cu->read_vgpr_storage(base + i, lane), fx.word(count + i, lane));
        state.wait(WaitCounterKind::Ds, 0);
      }
    }
  }
}

TEST(DsMemorySnapshot, FullWaveLoadPreservesSaturatingCounterEffects) {
  for (const bool split : {false, true}) {
    SnapshotFixture fx(split ? 32 : 64,
                       split ? rocjitsu::IsaFamily::Cdna5 : rocjitsu::IsaFamily::Cdna4, 32);
    ASSERT_NE(fx.wf, nullptr);
    auto &wf = *fx.wf;
    wf.set_exec(UINT64_MAX);
    wf.set_lds_size(1024);
    wf.lds().write32(0, 99);
    constexpr uint64_t pc = 0x1000;
    const auto words = split ? cdna5::build_vds(cdna5::kDsLoadB32Vds, {.addr = 0, .vdst = 1})
                             : cdna4::build_ds(cdna4::kDsReadB32Ds, {.addr = 0, .vdst = 1});
    fx.memory.write32(pc, words[0]);
    fx.memory.write32(pc + 4, words[1]);
    wf.pc = pc;
    wf.ensure_memory_wait_scoreboard();
    auto &counters = wf.wait_counters();
    counters.lgkmcnt = WaitCounters::LGKMCNT_MAX;
    counters.dscnt = WaitCounters::DSCNT_MAX;
    fx.cu->step();
    ASSERT_EQ(wf.pc, pc + 8);
    EXPECT_EQ(wf.state(), WfState::RUNNING);
    EXPECT_EQ(fx.cu->read_vgpr_storage(wf.vgpr_alloc().base + 1, 0), 99u);
    EXPECT_EQ(counters.lgkmcnt, WaitCounters::LGKMCNT_MAX - 1);
    EXPECT_EQ(counters.dscnt, WaitCounters::DSCNT_MAX - (split ? 1 : 0));
  }
}

TEST(DsMemorySnapshot, Cdna4DwordLoadRespectsAccumulatorBank) {
  SnapshotFixture fx(64, rocjitsu::IsaFamily::Cdna4, 32);
  ASSERT_NE(fx.wf, nullptr);
  auto &wf = *fx.wf;
  wf.ensure_memory_wait_scoreboard();
  wf.set_accum_offset(8);
  wf.set_lds_size(1024);
  wf.set_exec(UINT64_MAX);
  wf.lds().write32(0, 99);
  constexpr uint64_t pc = 0x1000;
  const auto words = cdna4::build_ds(cdna4::kDsReadB128Ds, {.addr = 0, .vdst = 6});
  fx.memory.write32(pc, words[0]);
  fx.memory.write32(pc + 4, words[1]);
  wf.pc = pc;
  fx.cu->write_vgpr(wf.vgpr_alloc().base + 6, 0, 42);
  fx.cu->step();
  ASSERT_EQ(wf.pc, pc + 8);
  EXPECT_EQ(fx.cu->read_vgpr_storage(wf.vgpr_alloc().base + 6, 0), 42u);
  EXPECT_TRUE(wf.wait_counters().empty());

  // ACC selects the other bank even when the tuple fits both.
  const auto acc = cdna4::build_ds(cdna4::kDsReadB128Ds, {.acc = 1, .addr = 0, .vdst = 4});
  wf.pc = pc + 64;
  fx.memory.write32(wf.pc, acc[0]);
  fx.memory.write32(wf.pc + 4, acc[1]);
  fx.cu->step();
  ASSERT_EQ(wf.pc, pc + 72);
  EXPECT_EQ(fx.cu->read_vgpr_storage(wf.vgpr_alloc().base + 6, 0), 42u);
  EXPECT_EQ(fx.cu->read_vgpr_storage(wf.vgpr_alloc().base + ACC_VGPR_OFFSET + 4, 63), 99u);
  EXPECT_TRUE(wf.wait_counters().empty());
}

TEST(DsMemorySnapshot, Cdna5TwoAddressLoadsPreserveAliasedSourceAndOffsetOrder) {
  constexpr uint32_t lds_base = 128;
  constexpr uint64_t pc = 0x1000;
  for (uint16_t op : {cdna5::kDsLoad2addrB32Vds, cdna5::kDsLoad2addrStride64B32Vds,
                      cdna5::kDsLoad2addrB64Vds, cdna5::kDsLoad2addrStride64B64Vds}) {
    SnapshotFixture fx(32, rocjitsu::IsaFamily::Cdna5);
    ASSERT_NE(fx.wf, nullptr);
    const bool b32 = op == cdna5::kDsLoad2addrB32Vds || op == cdna5::kDsLoad2addrStride64B32Vds;
    const bool stride64 =
        op == cdna5::kDsLoad2addrStride64B32Vds || op == cdna5::kDsLoad2addrStride64B64Vds;
    const uint32_t width = b32 ? 1 : 2;
    const uint32_t bytes = width * 4;
    // Both forms access payloads 64 elements apart. Reverse the stride-64 form.
    const auto words = cdna5::build_vds(op, {.offset0 = static_cast<uint8_t>(stride64 ? 2 : 1),
                                             .offset1 = static_cast<uint8_t>(stride64 ? 1 : 65),
                                             .addr = 31,
                                             .vdst = 31});
    fx.memory.write32(pc, words[0]);
    fx.memory.write32(pc + 4, words[1]);
    fx.wf->set_exec(UINT32_MAX);
    fx.wf->ensure_memory_wait_scoreboard();
    fx.wf->set_lds_base(lds_base);
    fx.wf->set_vgpr_msb_mode(0x41);
    const uint32_t reg = fx.wf->vgpr_alloc().base + 287;
    for (bool clipped : {false, true}) {
      SCOPED_TRACE(testing::Message() << op << " clipped=" << clipped);
      fx.wf->pc = pc;
      fx.wf->set_lds_size(1 + (clipped ? 95 : 96) * bytes);
      for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint32_t first = 1 + lane * bytes;
        fx.cu->write_vgpr(reg, lane, first - (stride64 ? 64 : 1) * bytes);
        for (uint32_t j = 0; j < 2 * width; ++j) {
          const bool upper = (j >= width) != stride64;
          fx.wf->lds().write32(lds_base + first + upper * 64 * bytes + j % width * 4,
                               fx.word(j + 1, lane));
        }
      }
      fx.cu->step();
      ASSERT_EQ(fx.wf->pc, pc + 8);
      EXPECT_TRUE(fx.wf->wait_counters().empty());
      auto *scoreboard = fx.wf->memory_wait_scoreboard();
      ASSERT_NE(scoreboard, nullptr);
      EXPECT_EQ(scoreboard->outstanding(WaitCounterKind::Ds), 1u);
      scoreboard->wait(WaitCounterKind::Ds, 0);
      for (uint32_t lane = 0; lane < 32; ++lane) {
        for (uint32_t j = 0; j < 2 * width; ++j) {
          const bool upper = (j >= width) != stride64;
          EXPECT_EQ(fx.cu->read_vgpr_storage(reg + j, lane),
                    clipped && upper && lane == 31 ? 0 : fx.word(j + 1, lane));
        }
      }
    }
  }
}

TEST(DsMemorySnapshot, Cdna5TwoAddressLoadsHandleIndependentWrapAndCoincidentOffsets) {
  SnapshotFixture fx(32, rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_exec(UINT32_MAX);
  fx.wf->ensure_memory_wait_scoreboard();
  fx.wf->set_lds_size(8);
  fx.wf->lds().write32(0, 42);
  fx.wf->lds().write32(4, 43);
  const uint32_t reg = fx.wf->vgpr_alloc().base + 4;
  for (uint8_t offset : {uint8_t{0}, uint8_t{1}}) {
    const auto words = cdna5::build_vds(cdna5::kDsLoad2addrB32Vds,
                                        {.offset0 = offset, .offset1 = 1, .addr = 4, .vdst = 4});
    const uint64_t pc = 0x1000 + offset * 0x100;
    fx.memory.write32(pc, words[0]);
    fx.memory.write32(pc + 4, words[1]);
    fx.wf->pc = pc;
    for (uint32_t lane = 0; lane < 32; ++lane) {
      fx.cu->write_vgpr(reg, lane, lane == 0 ? UINT32_MAX - 3 : 0);
    }
    fx.cu->step();
    ASSERT_EQ(fx.wf->pc, pc + 8);
    for (uint32_t lane = 0; lane < 32; ++lane) {
      const uint32_t second = lane == 0 ? 42 : 43;
      EXPECT_EQ(fx.cu->read_vgpr_storage(reg, lane), offset ? second : (lane == 0 ? 0u : 42u));
      EXPECT_EQ(fx.cu->read_vgpr_storage(reg + 1, lane), second);
    }
    ASSERT_NE(fx.wf->memory_wait_scoreboard(), nullptr);
    fx.wf->memory_wait_scoreboard()->wait(WaitCounterKind::Ds, 0);
  }
}

TEST(DsMemorySnapshot, Cdna5BankedAddressesWrapBeforeRelocation) {
  SnapshotFixture fx(32, rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_lds_base(128);
  fx.wf->set_vgpr_msb_mode(1); // SRC0 selects v256-v511.
  const auto words = cdna5::build_vds(
      cdna5::kDsLoadB32Vds, {.offset0 = kOffset & 0xff, .offset1 = kOffset >> 8, .addr = 1});
  for (uint32_t lane = 0; lane < 32; ++lane) {
    fx.cu->write_vgpr(fx.wf->vgpr_alloc().base + 257, lane, 4u * lane - 64u - kOffset);
  }
  for (bool observed : {false, true}) {
    fx.cu->set_plugin_group(observed ? fx.group : nullptr);
    for (uint32_t exec : {0u, 0x80010001u, UINT32_MAX}) {
      fx.wf->set_exec(exec);
      fx.observer->callbacks.clear();
      auto inst = fx.issue_encoded(words);
      ASSERT_NE(inst, nullptr);
      const auto *state = inst->data_as<VectorMemState>();
      ASSERT_NE(state, nullptr);
      for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint64_t address = 128u + uint64_t{4u * lane - 64u};
        EXPECT_EQ(state->per_lane_addr[lane], (exec & (1u << lane)) ? address : 0u);
      }
      std::vector<ReadCallback> expected;
      if (observed && exec) {
        expected.emplace_back(257, exec, ExecutionPlugin::kFullByteMask);
      }
      EXPECT_EQ(fx.observer->callbacks, expected);
    }
  }
}

TEST(DsMemorySnapshot, DsOffsetsWrapBeforeRelocation) {
  SnapshotFixture fx(64, rocjitsu::IsaFamily::Cdna4, 32);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_exec(1);
  fx.wf->set_lds_base(512);
  fx.wf->set_lds_size(512);
  fx.wf->set_m0(UINT32_MAX);
  const auto base = fx.wf->vgpr_alloc().base;
  fx.cu->write_vgpr(base, 0, 0xfffffffcu);
  fx.cu->write_vgpr(base + 1, 0, 17);
  fx.cu->write_vgpr(base + 2, 0, 29);
  auto &lds = fx.wf->lds();
  lds.write32(508, 99);
  lds.write32(512 + 252, 73);
  LocalMemPipeline pipe;
  auto issue = [&](auto words) {
    auto inst = fx.issue_encoded(words);
    ASSERT_NE(inst, nullptr);
    ASSERT_EQ(pipe.issue(inst.release(), *fx.wf), VmAccessOutcome::Complete);
  };

  ASSERT_NO_FATAL_FAILURE(issue(cdna4::build_ds(cdna4::kDsWriteB32, {.offset0 = 4, .data0 = 2})));
  EXPECT_EQ(lds.read32(512), 29u);
  ASSERT_NO_FATAL_FAILURE(
      issue(cdna4::build_ds(cdna4::kDsWrite2B32, {.offset1 = 1, .data0 = 2, .data1 = 1})));
  EXPECT_EQ(lds.read32(508), 99u);
  EXPECT_EQ(lds.read32(512), 17u);
  ASSERT_NO_FATAL_FAILURE(
      issue(cdna4::build_ds(cdna4::kDsRead2st64B32, {.offset1 = 1, .vdst = 4})));
  EXPECT_EQ(fx.cu->read_vgpr(base + 4, 0), 0u);
  EXPECT_EQ(fx.cu->read_vgpr(base + 5, 0), 73u);
  ASSERT_NO_FATAL_FAILURE(issue(cdna4::build_ds(
      cdna4::kDsWrxchg2RtnB32, {.offset0 = 1, .offset1 = 2, .data0 = 2, .data1 = 1, .vdst = 4})));
  EXPECT_EQ(fx.cu->read_vgpr(base + 4, 0), 17u);
  EXPECT_EQ(lds.read32(512), 29u);
  EXPECT_EQ(lds.read32(516), 17u);
}

TEST(DsMemorySnapshot, Cdna4ReturningAtomicRespectsAccumulatorSplit) {
  SnapshotFixture fx(64, rocjitsu::IsaFamily::Cdna4, 64);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_exec(1);
  fx.wf->set_lds_size(512);
  fx.wf->set_accum_vgpr_base(32);
  const auto base = fx.wf->vgpr_alloc().base;
  fx.cu->write_vgpr(base, 0, 0);
  fx.cu->write_vgpr(base + 1, 0, 29);
  fx.cu->write_vgpr(base + ACC_VGPR_OFFSET + 1, 0, 29);
  for (bool acc : {false, true}) {
    for (uint8_t dest : {31, 32, 64}) {
      SCOPED_TRACE(::testing::Message() << "acc=" << acc << " dest=" << unsigned(dest));
      fx.wf->lds().write32(0, 17);
      const auto result_reg = base + (acc ? ACC_VGPR_OFFSET : 0) + dest;
      fx.cu->write_vgpr(result_reg, 0, 99);
      auto inst = fx.issue_encoded(cdna4::build_ds(
          cdna4::kDsWrxchgRtnB32, {.acc = acc, .addr = 0, .data0 = 1, .vdst = dest}));
      ASSERT_NE(inst, nullptr);
      LocalMemPipeline pipe;
      ASSERT_EQ(pipe.issue(inst.release(), *fx.wf), VmAccessOutcome::Complete);
      EXPECT_EQ(fx.wf->lds().read32(0), dest < 32 ? 29u : 17u);
      EXPECT_EQ(fx.cu->read_vgpr(result_reg, 0), dest < 32 ? 17u : 99u);
    }
  }
}

TEST(DsMemorySnapshot, Cdna4ReturningAtomicChecksEveryDestinationBeforeMemoryUpdate) {
  SnapshotFixture fx(64, rocjitsu::IsaFamily::Cdna4, 32);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_exec(1);
  fx.wf->set_lds_size(512);
  const auto base = fx.wf->vgpr_alloc().base;
  fx.cu->write_vgpr(base, 0, 0);
  fx.cu->write_vgpr(base + 1, 0, 17);
  fx.cu->write_vgpr(base + 2, 0, 29);
  fx.cu->write_vgpr(base + 31, 0, 123);
  fx.wf->lds().write32(0, 41);
  fx.wf->lds().write32(4, 43);
  auto inst = fx.issue_encoded(cdna4::build_ds(
      cdna4::kDsWrxchg2RtnB32, {.offset1 = 1, .addr = 0, .data0 = 1, .data1 = 2, .vdst = 31}));
  ASSERT_NE(inst, nullptr);
  ASSERT_EQ(inst->data_as<VectorMemState>()->exec_mask, 0u);
  LocalMemPipeline pipe;
  ASSERT_EQ(pipe.issue(inst.release(), *fx.wf), VmAccessOutcome::Complete);
  EXPECT_EQ(fx.wf->lds().read32(0), 41u);
  EXPECT_EQ(fx.wf->lds().read32(4), 43u);
  EXPECT_EQ(fx.cu->read_vgpr(base + 31, 0), 123u);
}

TEST(DsMemorySnapshot, Cdna4BufferInvalidateScopesMatchL2Topology) {
  for (bool multiple_l2 : {false, true}) {
    SCOPED_TRACE(multiple_l2);
    SnapshotFixture fx(64, rocjitsu::IsaFamily::Cdna4, 32);
    ASSERT_NE(fx.wf, nullptr);
    fx.wf->set_exec(1);
    fx.l2.set_backing_memory(&fx.memory);
    std::optional<L2Cache> peer;
    if (multiple_l2) {
      peer.emplace("peer_xcd_l2", fx.l2.coherence_domain());
      peer->set_backing_memory(&fx.memory);
    }
    GlobalMemPipeline pipe(&fx.cu->l1_vector(), &fx.l2);
    const auto base = fx.wf->vgpr_alloc().base;
    auto load = [&]() {
      auto inst = fx.issue_encoded(
          cdna4::build_flat(cdna4::kFlatLoadDword, {.seg = 2, .addr = 0, .saddr = 127, .vdst = 2}));
      ASSERT_NE(inst, nullptr);
      ASSERT_EQ(pipe.issue(inst.release(), *fx.wf), VmAccessOutcome::Complete);
    };
    for (uint8_t scope = 0; scope < 4; ++scope) {
      SCOPED_TRACE(scope);
      const uint32_t address = 0x4000 + scope * L2Cache::LINE_SIZE;
      fx.cu->write_vgpr(base, 0, address);
      fx.cu->write_vgpr(base + 1, 0, 0u);
      fx.memory.write32(address, 41);
      ASSERT_NO_FATAL_FAILURE(load());
      EXPECT_EQ(fx.cu->read_vgpr(base + 2, 0), 41u);
      // Distinct contents expose which of the two cache levels was invalidated.
      const uint32_t l2_value = 42;
      ASSERT_EQ(
          fx.l2.write(address, reinterpret_cast<const uint8_t *>(&l2_value), sizeof(l2_value)),
          VmAccessOutcome::Complete);
      fx.memory.write32(address, 43);

      uint32_t coherent_value;
      const uint32_t coherent_address = address + 0x1000;
      fx.memory.write32(coherent_address, 7);
      ASSERT_EQ(fx.l2.read(coherent_address, reinterpret_cast<uint8_t *>(&coherent_value),
                           sizeof(coherent_value), Mtype::CC),
                VmAccessOutcome::Complete);
      fx.memory.write32(coherent_address, 8);
      const auto inst =
          cdna4::build_mubuf(cdna4::kBufferInv, {.sc0 = static_cast<uint8_t>(scope & 1),
                                                 .sc1 = static_cast<uint8_t>(scope >> 1)});
      ASSERT_NE(fx.issue_encoded(inst), nullptr);
      ASSERT_NO_FATAL_FAILURE(load());
      const uint32_t expected = scope < 2 ? 41u : scope == 2 && !multiple_l2 ? 42u : 43u;
      EXPECT_EQ(fx.cu->read_vgpr(base + 2, 0), expected);
      ASSERT_EQ(fx.l2.read(coherent_address, reinterpret_cast<uint8_t *>(&coherent_value),
                           sizeof(coherent_value), Mtype::RW),
                VmAccessOutcome::Complete);
      EXPECT_EQ(coherent_value, 7u);
    }
  }
}

// Seed the vector L1, the L2 and backing with 41, 42 and 43, run one cache
// invalidate, and reload: 41 means nothing was invalidated, 42 that only the
// vector L1 was, 43 that the L2 was discarded too.
template <typename Load, typename Invalidate>
uint32_t reload_after_invalidate(rocjitsu::IsaFamily arch, bool multiple_l2, Load load_words,
                                 Invalidate invalidate_words) {
  SnapshotFixture fx(32, arch, 32);
  EXPECT_NE(fx.wf, nullptr);
  if (!fx.wf)
    return 0;
  fx.wf->set_exec(1);
  fx.l2.set_backing_memory(&fx.memory);
  std::optional<L2Cache> peer;
  if (multiple_l2) {
    peer.emplace("peer_xcd_l2", fx.l2.coherence_domain());
    peer->set_backing_memory(&fx.memory);
  }
  GlobalMemPipeline pipe(&fx.cu->l1_vector(), &fx.l2);
  const auto base = fx.wf->vgpr_alloc().base;
  constexpr uint32_t address = 0x4000;
  fx.cu->write_vgpr(base, 0, address);
  fx.cu->write_vgpr(base + 1, 0, 0u);
  auto load = [&] {
    auto inst = fx.issue_encoded(load_words);
    EXPECT_NE(inst, nullptr);
    if (inst) {
      EXPECT_EQ(pipe.issue(inst.release(), *fx.wf), VmAccessOutcome::Complete);
    }
    return fx.cu->read_vgpr(base + 2, 0);
  };
  fx.memory.write32(address, 41);
  EXPECT_EQ(load(), 41u);
  const uint32_t l2_value = 42;
  EXPECT_EQ(fx.l2.write(address, reinterpret_cast<const uint8_t *>(&l2_value), sizeof(l2_value)),
            VmAccessOutcome::Complete);
  if (peer) {
    // An ordinary store on another XCD publishes to backing without
    // updating the reader's cached copy.
    const uint32_t peer_value = 43;
    EXPECT_EQ(
        peer->write(address, reinterpret_cast<const uint8_t *>(&peer_value), sizeof(peer_value)),
        VmAccessOutcome::Complete);
  } else {
    fx.memory.write32(address, 43);
  }
  if (const auto words = invalidate_words()) {
    EXPECT_NE(fx.issue_encoded(*words), nullptr);
  }
  const uint32_t value = load();
  if (value == 41u) {
    // An L1 hit would hide an unintended L2 invalidation at CU scope.
    uint32_t cached = 0;
    EXPECT_EQ(fx.l2.read(address, reinterpret_cast<uint8_t *>(&cached), sizeof(cached), Mtype::RW),
              VmAccessOutcome::Complete);
    EXPECT_EQ(cached, l2_value);
  }
  return value;
}

TEST(DsMemorySnapshot, Rdna3CacheInvalidatesKeepL2) {
  const auto load =
      rdna3::build_flat(rdna3::kFlatLoadB32Flat, {.seg = 2, .addr = 0, .saddr = 124, .vdst = 2});
  for (bool multiple_l2 : {false, true}) {
    SCOPED_TRACE(multiple_l2);
    EXPECT_EQ(reload_after_invalidate(rocjitsu::IsaFamily::Rdna3, multiple_l2, load,
                                      [] { return std::optional<std::array<uint32_t, 2>>{}; }),
              41u);
    for (const auto invalidate :
         {rdna3::build_mubuf(rdna3::kBufferGl0InvMubuf),
          rdna3::build_mubuf(rdna3::kBufferGl1InvMubuf), rdna3::build_smem(rdna3::kSGl1InvSmem)}) {
      SCOPED_TRACE(invalidate[0]);
      EXPECT_EQ(reload_after_invalidate(rocjitsu::IsaFamily::Rdna3, multiple_l2, load,
                                        [&] { return std::optional{invalidate}; }),
                42u);
    }
  }
}

// RDNA4 Table 16 and CDNA5 Table 13 leave both caches alone at scope 0.
// On either target, separate modeled L2s can retain stale peer data.
TEST(DsMemorySnapshot, Gfx12GlobalInvalidateScopesMatchL2Topology) {
  const auto check = [](rocjitsu::IsaFamily arch, auto load, auto invalidate) {
    for (bool multiple_l2 : {false, true}) {
      // Reloaded values in CU/WGP, SE, DEV, SYS order.
      const std::array expected{41u, 42u, multiple_l2 ? 43u : 42u, 43u};
      for (uint8_t scope = 0; scope < expected.size(); ++scope) {
        SCOPED_TRACE(::testing::Message() << "arch=" << int(arch) << " multiple_l2=" << multiple_l2
                                          << " scope=" << int(scope));
        EXPECT_EQ(reload_after_invalidate(arch, multiple_l2, load,
                                          [&] { return std::optional{invalidate(scope)}; }),
                  expected[scope]);
      }
    }
  };
  check(rocjitsu::IsaFamily::Rdna4,
        rdna4::build_vglobal(rdna4::kGlobalLoadB32Vglobal, {.saddr = 124, .vdst = 2, .vaddr = 0}),
        [](uint8_t scope) {
          return rdna4::build_vglobal(rdna4::kGlobalInvVglobal, {.scope = scope});
        });
  check(rocjitsu::IsaFamily::Cdna5,
        cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal, {.saddr = 124, .vdst = 2, .vaddr = 0}),
        [](uint8_t scope) {
          return cdna5::build_vglobal(cdna5::kGlobalInvVglobal, {.scope = scope});
        });
}

TEST(DsMemorySnapshot, RejectsUnimplementedGdsWithoutPreparingPayload) {
  SnapshotFixture fx(64, rocjitsu::IsaFamily::Cdna4, 16);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_exec(1);
  fx.cu->write_vgpr(fx.wf->vgpr_alloc().base, 0, 0);
  fx.cu->write_vgpr(fx.wf->vgpr_alloc().base + 1, 0, 42);
  fx.cu->set_plugin_group(fx.group);

  cdna4::DsBuilderFields fields{.gds = 1, .addr = 0, .data0 = 1};
  const auto words = cdna4::build_ds(cdna4::kDsWriteB32Ds, fields);
  auto decoder = Decoder::create(fx.arch);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
  ASSERT_NE(inst, nullptr);
  // The CU translates legacy throws into failures, so also check the callback directly.
  inst->execute(*inst, fx.wf);
  EXPECT_TRUE(fx.cu->execute_instruction(inst.get(), *fx.wf).failed());
  EXPECT_EQ(fx.wf->instruction_execution_error(),
            InstructionExecutionError::UnimplementedInstruction);
  EXPECT_EQ(inst->data(), nullptr);
  EXPECT_TRUE(fx.observer->reads.empty());

  fields.gds = 0;
  auto supported = fx.issue_encoded(cdna4::build_ds(cdna4::kDsWriteB32Ds, fields));
  ASSERT_NE(supported, nullptr);
  EXPECT_EQ(fx.wf->instruction_execution_error(), InstructionExecutionError::None);
  EXPECT_NE(supported->data(), nullptr);
  fx.wf->halt();
}

TEST(DsMemorySnapshot, DwordStoresPreservePayloadAndObservedValues) {
  constexpr std::array opcodes = {cdna4::kDsWriteB32Ds, cdna4::kDsWriteB64Ds, cdna4::kDsWriteB96Ds,
                                  cdna4::kDsWriteB128Ds};
  constexpr uint32_t wave_size = 64;
  SnapshotFixture fx(wave_size);
  ASSERT_NE(fx.wf, nullptr);
  fx.seed();
  fx.cu->set_plugin_group(fx.group);
  for (uint32_t width = 1; width <= opcodes.size(); ++width) {
    for (uint8_t data : {uint8_t{0}, uint8_t{254}, uint8_t{255}}) {
      for (bool acc : {false, true}) {
        for (bool alias : {false, true}) {
          for (uint64_t exec : {uint64_t{0}, uint64_t{0xa55aa55aa55aa55a}, ~uint64_t{0}}) {
            SCOPED_TRACE(testing::Message()
                         << "wave=" << wave_size << " width=" << width << " data=" << unsigned(data)
                         << " acc=" << acc << " alias=" << alias << " exec=" << exec);
            fx.wf->set_exec(exec);
            fx.wf->set_vgpr_write_mask(0x5555555555555555ull);
            fx.observer->reads.clear();
            fx.observer->callbacks.clear();
            const uint8_t address = alias ? data : 7;
            auto inst = fx.issue(opcodes[width - 1], data, address, acc);
            ASSERT_NE(inst, nullptr);
            const auto *state = inst->data_as<VectorMemState>();
            ASSERT_NE(state, nullptr);
            ASSERT_EQ(state->store_data.size(), wave_size * width * sizeof(uint32_t));
            EXPECT_EQ(state->exec_mask, exec);
            EXPECT_EQ(state->lane_mask, exec);
            std::set<Read> expected_reads;
            for (uint32_t lane = 0; lane < wave_size; ++lane) {
              const bool active = (exec >> lane) & 1;
              if (active) {
                expected_reads.emplace(address, lane, ExecutionPlugin::kFullByteMask,
                                       SnapshotFixture::word(address, lane));
              }
              const uint32_t expected_address =
                  active ? SnapshotFixture::word(address, lane) + kOffset + fx.wf->lds_base() : 0u;
              EXPECT_EQ(state->per_lane_addr[lane], expected_address);
              for (uint32_t element = 0; element < width; ++element) {
                const uint32_t reg = data + (acc ? 256u : 0u) + element;
                const uint32_t expected =
                    active && reg < 512 ? SnapshotFixture::word(reg, lane) : 0;
                uint32_t actual;
                std::memcpy(&actual, state->store_data.data() + (lane * width + element) * 4, 4);
                EXPECT_EQ(actual, expected);
                if (active && reg < 512) {
                  expected_reads.emplace(reg, lane, ExecutionPlugin::kFullByteMask, expected);
                }
              }
            }
            EXPECT_EQ(fx.observer->reads, expected_reads);
            std::vector<ReadCallback> expected_callbacks;
            if (exec) {
              expected_callbacks.emplace_back(address, exec, ExecutionPlugin::kFullByteMask);
              const uint32_t data_base = data + (acc ? 256u : 0u);
              if (data_base + width <= fx.register_count) {
                for (uint32_t element = 0; element < width; ++element) {
                  expected_callbacks.emplace_back(data_base + element, exec,
                                                  ExecutionPlugin::kFullByteMask);
                }
              } else {
                for (uint32_t lane = 0; lane < wave_size; ++lane) {
                  if ((exec >> lane) & 1) {
                    for (uint32_t element = 0; element < width; ++element) {
                      if (data_base + element < fx.register_count) {
                        expected_callbacks.emplace_back(data_base + element, uint64_t{1} << lane,
                                                        ExecutionPlugin::kFullByteMask);
                      }
                    }
                  }
                }
              }
            }
            EXPECT_EQ(fx.observer->callbacks, expected_callbacks);
          }
        }
      }
    }
  }
}

TEST(DsMemorySnapshot, DualLoadsPreserveAddressesAndPerLaneObservations) {
  for (const auto arch : {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Cdna5}) {
    const uint32_t wave_size = arch == rocjitsu::IsaFamily::Cdna4 ? 64 : 32;
    SnapshotFixture fx(wave_size, arch, 16);
    ASSERT_NE(fx.wf, nullptr);
    fx.seed();
    const std::array<uint16_t, 4> opcodes =
        arch == rocjitsu::IsaFamily::Cdna4
            ? std::array{cdna4::kDsRead2B32Ds, cdna4::kDsRead2st64B32Ds, cdna4::kDsRead2B64Ds,
                         cdna4::kDsRead2st64B64Ds}
            : std::array{cdna5::kDsLoad2addrB32Vds, cdna5::kDsLoad2addrStride64B32Vds,
                         cdna5::kDsLoad2addrB64Vds, cdna5::kDsLoad2addrStride64B64Vds};
    const uint64_t wave_mask = wave_size == 64 ? ~uint64_t{0} : 0xffffffffull;
    for (bool observed : {false, true}) {
      fx.cu->set_plugin_group(observed ? fx.group : nullptr);
      for (uint32_t kind = 0; kind < opcodes.size(); ++kind) {
        for (uint8_t address : {uint8_t{3}, uint8_t{15}, uint8_t{16}}) {
          for (uint64_t exec : {uint64_t{0}, uint64_t{0xa55aa55aa55aa55a} & wave_mask, wave_mask}) {
            SCOPED_TRACE(testing::Message()
                         << "arch=" << arch << " kind=" << kind << " address=" << unsigned(address)
                         << " observed=" << observed << " exec=" << exec);
            fx.wf->set_exec(exec);
            fx.observer->callbacks.clear();
            std::array<uint32_t, 2> words;
            if (arch == rocjitsu::IsaFamily::Cdna4) {
              words = cdna4::build_ds(opcodes[kind],
                                      {.offset0 = 1, .offset1 = 3, .addr = address, .vdst = 4});
            } else {
              words = cdna5::build_vds(opcodes[kind],
                                       {.offset0 = 1, .offset1 = 3, .addr = address, .vdst = 4});
            }
            auto inst = fx.issue_encoded(words);
            ASSERT_NE(inst, nullptr);
            const auto *state = inst->data_as<VectorMemState>();
            ASSERT_NE(state, nullptr);
            EXPECT_EQ(state->lane_mask, exec);
            EXPECT_EQ(state->exec_mask, exec);
            const uint32_t scale = (kind < 2 ? 4u : 8u) * (kind % 2 ? 64u : 1u);
            std::vector<ReadCallback> expected_callbacks;
            for (uint32_t lane = 0; lane < wave_size; ++lane) {
              const bool active = (exec >> lane) & 1;
              const uint32_t base = address < 16 ? SnapshotFixture::word(address, lane) : 0;
              EXPECT_EQ(state->per_lane_addr[lane], active ? base + scale + fx.wf->lds_base() : 0);
              EXPECT_EQ(state->ds2_per_lane_addr[lane],
                        active ? base + 3 * scale + fx.wf->lds_base() : 0);
              // CDNA4 owns a full physical block including its accumulator
              // bank; v16 is an unseeded zero register there. CDNA5's block
              // ends at v15 in this fixture.
              if (observed && active && (arch == rocjitsu::IsaFamily::Cdna4 || address < 16)) {
                expected_callbacks.emplace_back(address, uint64_t{1} << lane,
                                                ExecutionPlugin::kFullByteMask);
              }
            }
            EXPECT_EQ(fx.observer->callbacks, expected_callbacks);
          }
        }
      }
    }
  }
}

TEST(DsMemorySnapshot, DualB64LoadsWriteBothWordsOfEachActiveLane) {
  for (const auto arch : {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Cdna5}) {
    const uint32_t size = arch == rocjitsu::IsaFamily::Cdna4 ? 64 : 32;
    SnapshotFixture fx(size, arch, 16);
    ASSERT_NE(fx.wf, nullptr);
    fx.wf->set_lds_size(size * 16);
    fx.wf->set_m0(UINT32_MAX);
    const auto base = fx.wf->vgpr_alloc().base;
    // Overwrite the address register with the first result. The second address
    // must still come from the snapshot taken at issue.
    const auto words =
        arch == rocjitsu::IsaFamily::Cdna4
            ? cdna4::build_ds(cdna4::kDsRead2B64Ds, {.offset1 = 1, .addr = 4, .vdst = 4})
            : cdna5::build_vds(cdna5::kDsLoad2addrB64Vds, {.offset1 = 1, .addr = 4, .vdst = 4});
    const uint64_t full = size == 64 ? UINT64_MAX : uint64_t{UINT32_MAX};
    for (uint64_t exec : {full, full & uint64_t{0xa55aa55aa55aa55a}}) {
      SCOPED_TRACE(testing::Message() << "arch=" << arch << " exec=" << exec);
      fx.seed();
      fx.wf->set_exec(exec);
      for (uint32_t lane = 0; lane < size; ++lane) {
        fx.cu->write_vgpr(base + 4, lane, lane * 16);
        for (uint32_t i = 0; i < 4; ++i) {
          fx.wf->lds().write32(lane * 16 + i * 4, fx.word(i + 8, lane));
        }
      }
      auto inst = fx.issue_encoded(words);
      ASSERT_NE(inst, nullptr);
      LocalMemPipeline pipe;
      ASSERT_EQ(pipe.issue(inst.release(), *fx.wf), VmAccessOutcome::Complete);
      for (uint32_t lane = 0; lane < size; ++lane) {
        for (uint32_t i = 0; i < 4; ++i) {
          const uint32_t old = i == 0 ? lane * 16 : fx.word(i + 4, lane);
          const uint32_t expected = (exec >> lane) & 1 ? fx.word(i + 8, lane) : old;
          EXPECT_EQ(fx.cu->read_vgpr(base + 4 + i, lane), expected)
              << "lane=" << lane << " word=" << i;
        }
      }
    }
  }
}

TEST(DsMemorySnapshot, DualB64LoadsMirrorSharedVgprsInBothResults) {
  SnapshotFixture fx(64, rocjitsu::IsaFamily::Rdna2, 32);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_shared_vgpr_count(16);
  fx.wf->set_exec(UINT64_MAX);
  fx.wf->set_lds_size(64 * 16);
  fx.wf->set_m0(UINT32_MAX);
  const auto base = fx.wf->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < 64; ++lane) {
    fx.cu->write_vgpr(base + 4, lane, lane * 16);
    for (uint32_t i = 0; i < 4; ++i) {
      fx.wf->lds().write32(lane * 16 + i * 4, fx.word(i + 8, lane));
    }
  }

  // v[15:16] straddles the private/shared boundary. v[17:18] is entirely shared.
  auto inst = fx.issue_encoded(
      rdna2::build_ds(rdna2::kDsRead2B64Ds, {.offset1 = 1, .addr = 4, .vdst = 15}));
  ASSERT_NE(inst, nullptr);
  LocalMemPipeline pipe;
  ASSERT_EQ(pipe.issue(inst.release(), *fx.wf), VmAccessOutcome::Complete);

  for (uint32_t lane = 0; lane < 64; ++lane) {
    EXPECT_EQ(fx.cu->read_vgpr(base + 15, lane), fx.word(8, lane)) << "lane=" << lane;
    // The upper lane writes last and its word must be visible in both halves.
    for (uint32_t i = 1; i < 4; ++i) {
      EXPECT_EQ(fx.cu->read_vgpr(base + 15 + i, lane), fx.word(i + 8, lane | 32u))
          << "lane=" << lane << " word=" << i;
    }
  }
}

TEST(DsMemorySnapshot, OutstandingLogicalZeroPayloadSurvivesLaterIssue) {
  for (const auto &target : kStoreTargets) {
    for (uint32_t wave_size : target.wave_sizes) {
      if (wave_size == 0) {
        continue;
      }
      SCOPED_TRACE(testing::Message() << "arch=" << target.arch << " wave=" << wave_size);
      SnapshotFixture fx(wave_size, target.arch, 256);
      ASSERT_NE(fx.wf, nullptr);
      fx.wf->set_exec(wave_size == 64 ? ~uint64_t{0} : 0xffffffffu);
      const auto words = target.encode(target.opcodes[1], 0, 0);
      auto first = fx.issue_encoded(words);
      ASSERT_NE(first, nullptr);
      const auto payload = first->data_as<VectorMemState>()->store_data;
      const auto addresses = first->data_as<VectorMemState>()->per_lane_addr;
      EXPECT_TRUE(std::ranges::all_of(payload, [](uint8_t byte) { return byte == 0; }));
      fx.seed();
      const uint64_t full = fx.wf->exec();
      fx.wf->set_lds_base(1024);
      fx.cu->write_vgpr(fx.wf->vgpr_alloc().base, wave_size - 1, 0u - kOffset);
      for (uint64_t mask : {full, full >> (wave_size / 2), full & uint64_t{0x8000000180000001}}) {
        fx.wf->set_exec(mask);
        auto second = fx.issue_encoded(words);
        ASSERT_NE(second, nullptr);
        const auto *state = second->data_as<VectorMemState>();
        ASSERT_NE(state, nullptr);
        EXPECT_NE(state->store_data, payload);
        for (uint32_t lane = 0; lane < wave_size; ++lane) {
          const uint32_t relative =
              lane + 1 == wave_size ? 0u : SnapshotFixture::word(0, lane) + kOffset;
          const uint64_t address = uint64_t{fx.wf->lds_base()} + relative;
          EXPECT_EQ(state->per_lane_addr[lane], (mask & (uint64_t{1} << lane)) ? address : 0u);
        }
      }
      EXPECT_EQ(first->data_as<VectorMemState>()->store_data, payload);
      EXPECT_EQ(first->data_as<VectorMemState>()->per_lane_addr, addresses);
    }
  }
}

TEST(DsMemorySnapshot, SubwordStoresPreservePayloadAndPerLaneObservations) {
  constexpr uint8_t address = 3, data = 11;
  constexpr uint8_t masks[] = {0x1, 0x3, 0x4, 0xc};
  for (const auto &target : kStoreTargets) {
    for (uint32_t width : target.wave_sizes) {
      if (!width) {
        continue;
      }
      SnapshotFixture fx(width, target.arch, 256);
      ASSERT_NE(fx.wf, nullptr);
      for (uint32_t lane = 0; lane < width; ++lane) {
        fx.cu->write_vgpr(fx.wf->vgpr_alloc().base + data, lane, SnapshotFixture::word(data, lane));
      }
      for (bool observed : {false, true}) {
        fx.cu->set_plugin_group(observed ? fx.group : nullptr);
        for (size_t i = 0; i < target.subword_opcodes.size(); ++i) {
          const auto words = target.encode(target.subword_opcodes[i], data, address);
          const unsigned bytes = i % 2 + 1;
          const unsigned shift = i < 2 ? 0 : 16;
          for (uint64_t exec :
               {uint64_t{0}, uint64_t{0x8001000180010001}, uint64_t{UINT32_MAX}, ~uint64_t{0}}) {
            exec &= width == 32 ? UINT32_MAX : UINT64_MAX;
            SCOPED_TRACE(testing::Message() << target.arch << " width=" << width << " exec=" << exec
                                            << " observed=" << observed << " mask=" << +masks[i]);
            fx.wf->set_exec(exec);
            fx.observer->callbacks.clear();
            auto inst = fx.issue_encoded(words);
            ASSERT_NE(inst, nullptr);
            const auto *state = inst->data_as<VectorMemState>();
            ASSERT_NE(state, nullptr);
            ASSERT_EQ(state->store_data.size(), width * bytes);
            std::vector<ReadCallback> expected;
            if (observed && exec) {
              expected.emplace_back(address, exec, ExecutionPlugin::kFullByteMask);
            }
            for (uint32_t lane = 0; lane < width; ++lane) {
              const auto bit = uint64_t{1} << lane;
              const uint32_t word = exec & bit ? SnapshotFixture::word(data, lane) : 0;
              uint32_t actual = 0;
              std::memcpy(&actual, state->store_data.data() + lane * bytes, bytes);
              EXPECT_EQ(actual, (word >> shift) & (bytes == 1 ? 0xffu : 0xffffu));
              if (observed && (exec & bit)) {
                expected.emplace_back(data, bit, masks[i]);
              }
            }
            EXPECT_EQ(fx.observer->callbacks, expected);
          }
        }
      }
    }
  }
}

TEST(DsMemorySnapshot, BankedSubwordStoreCannotReadTheNextWave) {
  SnapshotFixture fx(32, rocjitsu::IsaFamily::Cdna5, 256, 2);
  ASSERT_NE(fx.wf, nullptr);
  auto *neighbor = fx.cu->dispatch_wf(1, 0, 104, 256, 32);
  ASSERT_NE(neighbor, nullptr);
  ASSERT_EQ(neighbor->vgpr_alloc().base, fx.wf->vgpr_alloc().base + 256);
  fx.cu->write_vgpr(neighbor->vgpr_alloc().base, 31, 0xaabbccdd);
  fx.wf->set_vgpr_msb_mode(1u << 2); // SRC1 selects v256.
  fx.wf->set_exec(UINT32_MAX);
  for (bool observed : {false, true}) {
    fx.cu->set_plugin_group(observed ? fx.group : nullptr);
    fx.observer->callbacks.clear();
    auto inst = fx.issue_encoded(cdna5::build_vds(cdna5::kDsStoreB16Vds, {.addr = 7, .data0 = 0}));
    ASSERT_NE(inst, nullptr);
    const auto *state = inst->data_as<VectorMemState>();
    ASSERT_NE(state, nullptr);
    EXPECT_EQ(state->store_data, std::vector<uint8_t>(32 * 2));
    std::vector<ReadCallback> expected;
    if (observed) {
      expected.emplace_back(7, UINT32_MAX, ExecutionPlugin::kFullByteMask);
    }
    EXPECT_EQ(fx.observer->callbacks, expected);
  }
}

TEST(DsMemorySnapshot, DwordStoresCoverEveryGeneratedTarget) {
  constexpr uint8_t data = 11, address = 7;
  for (const auto &target : kStoreTargets) {
    for (uint32_t wave_size : target.wave_sizes) {
      if (wave_size == 0) {
        continue;
      }
      SnapshotFixture fx(wave_size, target.arch, 256);
      ASSERT_NE(fx.wf, nullptr);
      fx.seed();
      fx.cu->set_plugin_group(fx.group);
      for (size_t store = 0; store <= target.opcodes.size(); ++store) {
        const bool addtid = store == target.opcodes.size();
        // CDNA5 ADDTID uses a separate generator unchanged by this optimization.
        if (addtid && !target.addtid_opcode) {
          continue;
        }
        const uint32_t width = addtid ? 1 : store + 1;
        const uint16_t opcode = addtid ? *target.addtid_opcode : target.opcodes[store];
        for (uint64_t exec : {uint64_t{0}, uint64_t{0xa55aa55aa55aa55a}, ~uint64_t{0}}) {
          exec &= wave_size == 64 ? ~uint64_t{0} : 0xffffffffu;
          SCOPED_TRACE(testing::Message()
                       << "arch=" << target.arch << " wave=" << wave_size << " opcode=" << opcode
                       << " width=" << width << " exec=" << exec);
          fx.wf->set_exec(exec);
          fx.observer->reads.clear();
          fx.observer->callbacks.clear();
          auto inst = fx.issue_encoded(target.encode(opcode, data, address));
          ASSERT_NE(inst, nullptr);
          const auto *state = inst->data_as<VectorMemState>();
          ASSERT_NE(state, nullptr);
          ASSERT_EQ(state->store_data.size(), wave_size * width * sizeof(uint32_t));
          EXPECT_EQ(state->exec_mask, exec);
          EXPECT_EQ(state->lane_mask, exec);
          std::set<Read> expected_reads;
          for (uint32_t lane = 0; lane < wave_size; ++lane) {
            const bool active = (exec >> lane) & 1;
            if (active && !addtid) {
              expected_reads.emplace(address, lane, ExecutionPlugin::kFullByteMask,
                                     SnapshotFixture::word(address, lane));
            }
            if (!addtid) {
              EXPECT_EQ(state->per_lane_addr[lane],
                        active ? SnapshotFixture::word(address, lane) + kOffset + fx.wf->lds_base()
                               : 0u);
            }
            for (uint32_t element = 0; element < width; ++element) {
              const uint32_t expected = active ? SnapshotFixture::word(data + element, lane) : 0;
              uint32_t actual;
              std::memcpy(&actual, state->store_data.data() + (lane * width + element) * 4, 4);
              EXPECT_EQ(actual, expected);
              if (active) {
                expected_reads.emplace(data + element, lane, ExecutionPlugin::kFullByteMask,
                                       expected);
              }
            }
          }
          if (addtid) {
            // Address generation predates this snapshot optimization. Check only
            // the data-register observations without fixing its ADDR behavior here.
            std::erase_if(fx.observer->reads,
                          [](const Read &read) { return std::get<0>(read) == address; });
            std::erase_if(fx.observer->callbacks, [](const ReadCallback &callback) {
              return std::get<0>(callback) == address;
            });
          }
          EXPECT_EQ(fx.observer->reads, expected_reads);
          std::vector<ReadCallback> expected_callbacks;
          if (exec) {
            if (!addtid) {
              expected_callbacks.emplace_back(address, exec, ExecutionPlugin::kFullByteMask);
            }
            for (uint32_t element = 0; element < width; ++element) {
              expected_callbacks.emplace_back(data + element, exec, ExecutionPlugin::kFullByteMask);
            }
          }
          EXPECT_EQ(fx.observer->callbacks, expected_callbacks);
        }
      }
    }
  }
}

TEST(DsMemorySnapshot, BoundaryFallbackDoesNotReadNeighborWave) {
  for (uint16_t opcode : {cdna4::kDsWriteB96Ds, cdna4::kDsWriteB128Ds}) {
    SnapshotFixture fx(64, rocjitsu::IsaFamily::Cdna4, 512, 2);
    ASSERT_NE(fx.wf, nullptr);
    auto *neighbor = fx.cu->dispatch_wf(1, 0, 104, 512, 64);
    ASSERT_NE(neighbor, nullptr);
    ASSERT_EQ(neighbor->vgpr_alloc().base, fx.wf->vgpr_alloc().base + 512);
    fx.wf->set_exec(1);
    fx.cu->write_vgpr(fx.wf->vgpr_alloc().base + 511, 0, 0x11223344);
    for (uint32_t reg = 0; reg < 3; ++reg) {
      fx.cu->write_vgpr(neighbor->vgpr_alloc().base + reg, 0, 0xaabbcc00 + reg);
    }
    fx.cu->set_plugin_group(fx.group);
    auto inst = fx.issue(opcode, 255, 7, true);
    ASSERT_NE(inst, nullptr);
    const auto *state = inst->data_as<VectorMemState>();
    ASSERT_NE(state, nullptr);
    const uint32_t width = opcode == cdna4::kDsWriteB96Ds ? 3 : 4;
    ASSERT_EQ(state->store_data.size(), 64 * width * sizeof(uint32_t));
    for (uint32_t element = 0; element < width; ++element) {
      SCOPED_TRACE(testing::Message() << "width=" << width << " element=" << element);
      uint32_t value;
      std::memcpy(&value, state->store_data.data() + element * sizeof(value), sizeof(value));
      EXPECT_EQ(value, element == 0 ? 0x11223344u : 0u);
    }
    const std::vector<ReadCallback> expected = {{7, 1, ExecutionPlugin::kFullByteMask},
                                                {511, 1, ExecutionPlugin::kFullByteMask}};
    EXPECT_EQ(fx.observer->callbacks, expected);
  }
}

TEST(DsMemorySnapshot, Rdna4Wave32BoundaryFallbackPreservesPayloadAndCallbacks) {
  constexpr uint32_t wave_size = 32;
  constexpr uint8_t data = 255, address = 7;
  constexpr uint64_t exec = (uint64_t{1} << 1) | (uint64_t{1} << 17) | (uint64_t{1} << 31);
  for (uint16_t opcode : {rdna4::kDsStoreB96Vds, rdna4::kDsStoreB128Vds}) {
    SnapshotFixture fx(wave_size, rocjitsu::IsaFamily::Rdna4, 256, 2);
    ASSERT_NE(fx.wf, nullptr);
    auto *neighbor = fx.cu->dispatch_wf(1, 0, 104, 256, wave_size);
    ASSERT_NE(neighbor, nullptr);
    ASSERT_EQ(neighbor->vgpr_alloc().base, fx.wf->vgpr_alloc().base + 256);
    fx.seed();
    for (uint32_t reg = 0; reg < 3; ++reg) {
      for (uint32_t lane = 0; lane < wave_size; ++lane) {
        fx.cu->write_vgpr(neighbor->vgpr_alloc().base + reg, lane, 0xaabbcc00 + reg);
      }
    }
    fx.wf->set_exec(exec);
    fx.cu->set_plugin_group(fx.group);
    auto inst = fx.issue_encoded(
        encode_store<rdna4::VdsBuilderFields, rdna4::build_vds>(opcode, data, address));
    ASSERT_NE(inst, nullptr);
    const auto *state = inst->data_as<VectorMemState>();
    ASSERT_NE(state, nullptr);
    const uint32_t width = opcode == rdna4::kDsStoreB96Vds ? 3 : 4;
    ASSERT_EQ(state->store_data.size(), wave_size * width * sizeof(uint32_t));
    EXPECT_EQ(state->exec_mask, exec);
    EXPECT_EQ(state->lane_mask, exec);
    std::set<Read> expected_reads;
    std::vector<ReadCallback> expected_callbacks = {
        {address, exec, ExecutionPlugin::kFullByteMask}};
    for (uint32_t lane = 0; lane < wave_size; ++lane) {
      SCOPED_TRACE(testing::Message() << "width=" << width << " lane=" << lane);
      const bool active = (exec >> lane) & 1;
      EXPECT_EQ(state->per_lane_addr[lane],
                active ? SnapshotFixture::word(address, lane) + kOffset + fx.wf->lds_base() : 0u);
      for (uint32_t element = 0; element < width; ++element) {
        uint32_t value;
        std::memcpy(&value, state->store_data.data() + (lane * width + element) * sizeof(value),
                    sizeof(value));
        EXPECT_EQ(value, active && element == 0 ? SnapshotFixture::word(data, lane) : 0u);
      }
      if (active) {
        expected_reads.emplace(address, lane, ExecutionPlugin::kFullByteMask,
                               SnapshotFixture::word(address, lane));
        expected_reads.emplace(data, lane, ExecutionPlugin::kFullByteMask,
                               SnapshotFixture::word(data, lane));
        expected_callbacks.emplace_back(data, uint64_t{1} << lane, ExecutionPlugin::kFullByteMask);
      }
    }
    EXPECT_EQ(fx.observer->reads, expected_reads);
    EXPECT_EQ(fx.observer->callbacks, expected_callbacks);
  }
}

} // namespace
