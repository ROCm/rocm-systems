// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file register_access_test.cpp
/// @brief Tests for the AMDGPU instruction-facing register access facade.
///
/// @details These tests enforce the boundary beneath generated instructions:
/// observed read masks constrain returned data and observed write masks
/// constrain modified storage. They also cover decoded execution-callback
/// backend preflight and the decoded SGPR storage boundary. End-to-end callback
/// observation lives in execution_plugin_test.cpp.

#include "decode_test_util.h"
#include "rj_cpu/rj_cpu.h"
#include "rocjitsu/isa/isa_family.h"
#ifdef __linux__
#include <dlfcn.h>
#include <filesystem>
#endif

#include "compute_unit_test_util.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/cdna3/sgpr_layout.h"
#include "rocjitsu/isa/arch/amdgpu/cdna5/addr_calc.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/operand.h"
#include "rocjitsu/isa/arch/amdgpu/rdna4/addr_calc.h"
#include "rocjitsu/isa/arch/amdgpu/shared/dpp_sdwa_ops.h"
#include "rocjitsu/isa/arch/amdgpu/shared/operand_adapters.h"
#include "rocjitsu/isa/arch/amdgpu/shared/rj_arith_dense_matrix_exec.h"
#include "rocjitsu/isa/arch/amdgpu/shared/rj_arith_lane_exec.h"
#include "rocjitsu/isa/arch/amdgpu/shared/rj_arith_vector_exec.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_read.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_resolve.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_selectors.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/instruction_compute_unit_view.h"
#include "rocjitsu/vm/amdgpu/cu/mem_state.h"
#include "rocjitsu/vm/amdgpu/cu/memory_pipeline.h"
#include "rocjitsu/vm/amdgpu/cu/memory_wait_scoreboard.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/plugins/execution_plugin.h"
#include "rocjitsu/vm/plugins/execution_plugin_group.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace rocjitsu;
using namespace rocjitsu::amdgpu;

template <typename T>
concept ExposesRawComputeUnit = requires(T &value) { value.raw_cu(); };

template <typename T>
concept ExposesRawVgprData = requires(T &value) { value.raw_vgpr_data(0); };

template <typename T>
concept ExposesReadRegionRegData = requires(const T &value) { value.reg_data(0); };

static_assert(!ExposesReadRegionRegData<RegisterAccess::VgprReadRegion>);

template <typename T>
concept ExposesUnobservedVgprWrite = requires(T &value) { value.write_vgpr_storage(0, 0, 0); };

template <typename T>
concept ExposesUnobservedSgprWrite = requires(T &value) { value.write_sgpr(0, 0); };

static_assert(!ExposesRawComputeUnit<InstructionComputeUnitView>);
static_assert(!std::is_copy_assignable_v<InstructionComputeUnitView>);
static_assert(!std::is_move_assignable_v<InstructionComputeUnitView>);
static_assert(!ExposesRawComputeUnit<Wavefront>);
static_assert(!ExposesRawVgprData<InstructionComputeUnitView>);
static_assert(!ExposesUnobservedVgprWrite<InstructionComputeUnitView>);
static_assert(!ExposesUnobservedSgprWrite<InstructionComputeUnitView>);
static_assert(!std::is_move_constructible_v<ScopedOperandDelegate>);
static_assert(!std::is_move_assignable_v<ScopedOperandDelegate>);

// Small test windows are independent of the CPU's vector width.
template <typename View>
Result publish_words(const View &view, uint32_t base, uint32_t value, uint64_t mask) {
  std::array<uint32_t, 8> values;
  values.fill(value);
  return view.copy_from(base, values.data(), values.size(), mask);
}
// Pair publication keeps arithmetic's low/high word-array representation.
template <typename View>
Result publish_pair_words(const View &view, uint32_t base, uint32_t low, uint32_t high,
                          uint64_t mask, uint32_t count = 8) {
  std::array<uint32_t, 8> lows, highs;
  lows.fill(low);
  highs.fill(high);
  return view.copy_from(base, lows.data(), highs.data(), count, mask);
}
// Retain the numeric-value cases without reintroducing a packed transport type.
template <typename View>
Result publish_wide(const View &view, uint32_t base, uint64_t value, uint64_t mask) {
  return publish_pair_words(view, base, uint32_t(value), uint32_t(value >> 32), mask, 4);
}

constexpr uint32_t kSgprsPerWave = 104;
constexpr uint32_t kVgprsPerWave = 256;

struct ReadEvent {
  const Wavefront *wavefront = nullptr;
  uint32_t physical_reg = 0;
  uint64_t lane_mask = 0;
  uint8_t byte_mask = 0;
};

struct WriteEvent {
  const Wavefront *wavefront = nullptr;
  uint32_t physical_reg = 0;
  uint64_t lane_mask = 0;
  uint8_t byte_mask = 0;
};

class RecordingPlugin : public ExecutionPlugin {
public:
  RecordingPlugin() : ExecutionPlugin("register_access_recorder") {}

  void onAmdgpuReadVgprLanes(const Wavefront *wf, uint32_t physical_reg, uint64_t lane_mask,
                             uint8_t byte_mask) override {
    reads.push_back({wf, physical_reg, lane_mask, byte_mask});
  }

  void onAmdgpuReadSgpr(const Wavefront *wf, uint32_t physical_reg) override {
    sgpr_reads.push_back(physical_reg);
    sgpr_read_wavefronts.push_back(wf);
  }

  void onAmdgpuReadScalarRegister(const Wavefront *wf, RegisterRef reg) override {
    ExecutionPlugin::onAmdgpuReadScalarRegister(wf, reg);
    scalar_reads.push_back(reg);
    scalar_read_wavefronts.push_back(wf);
  }

  void onAmdgpuWriteScalarRegister(const Wavefront *wf, RegisterRef reg) override {
    scalar_writes.push_back(reg);
    scalar_write_wavefronts.push_back(wf);
    if (wf && reg.cls == RegClass::SGPR) {
      for (uint32_t offset = 0; offset < reg.width; ++offset) {
        sgpr_writes.push_back(wf->sgpr_alloc().base + reg.index + offset);
        sgpr_write_wavefronts.push_back(wf);
      }
    }
  }

  void onAmdgpuWriteVgprLanes(const Wavefront *wf, uint32_t physical_reg, uint64_t lane_mask,
                              uint8_t byte_mask) override {
    writes.push_back({wf, physical_reg, lane_mask, byte_mask});
  }

  std::vector<ReadEvent> reads;
  std::vector<WriteEvent> writes;
  std::vector<uint32_t> sgpr_reads;
  std::vector<const Wavefront *> sgpr_read_wavefronts;
  std::vector<uint32_t> sgpr_writes;
  std::vector<const Wavefront *> sgpr_write_wavefronts;
  std::vector<RegisterRef> scalar_reads;
  std::vector<const Wavefront *> scalar_read_wavefronts;
  std::vector<RegisterRef> scalar_writes;
  std::vector<const Wavefront *> scalar_write_wavefronts;
};

struct Fixture {
  ScopedIsaExecutionBackend execution_backend_scope;
  GpuMemory gpu_mem{"register_access_mem"};
  L2Cache l2{"register_access_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  std::shared_ptr<ExecutionPluginGroup> plugin_group;
  RecordingPlugin *plugin = nullptr;
  Wavefront *wf = nullptr;

  explicit Fixture(rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Cdna4,
                   uint32_t requested_sgprs = kSgprsPerWave, uint32_t wavefront_slots = 1,
                   uint32_t vgprs_per_wave = kVgprsPerWave, uint32_t wave_size = 0,
                   uint32_t requested_vgprs = 0)
      : execution_backend_scope(arch == rocjitsu::IsaFamily::Cdna5 ? &cdna5::execution_backend()
                                : arch == rocjitsu::IsaFamily::Rdna4
                                    ? &rdna4::execution_backend()
                                    : &cdna4::execution_backend()) {
    ComputeUnitCore::Config cfg{};
    cfg.arch = arch;
    cfg.num_wf_slots = wavefront_slots;
    cfg.sgprs_per_wf = kSgprsPerWave;
    cfg.vgprs_per_wf = vgprs_per_wave;
    cfg.lds_size_kb = 64;
    rocjitsu::test::initialize_compute_unit(cu, "register_access_cu", cfg, &gpu_mem, &l2);
    if (!cu) {
      return;
    }

    plugin_group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    auto recorder = std::make_unique<RecordingPlugin>();
    plugin = recorder.get();
    plugin_group->add(std::move(recorder));
    cu->set_plugin_group(plugin_group);

    wf = cu->dispatch_wf(/*wg_id=*/0, /*pc=*/0, requested_sgprs,
                         requested_vgprs ? requested_vgprs : vgprs_per_wave, wave_size);
  }

  uint32_t sgpr_base() const { return wf->sgpr_alloc().base; }
  uint32_t vgpr_base() const { return wf->vgpr_alloc().base; }
};

TEST(RegisterAccessTest, WaveAccessUsesItsOwnerAndForeignViewsCannotReachEitherBlock) {
  Fixture owner(IsaFamily::Cdna5);
  Fixture other(IsaFamily::Cdna5);
  ASSERT_NE(owner.wf, nullptr);
  ASSERT_NE(other.wf, nullptr);
  ASSERT_EQ(owner.sgpr_base(), other.sgpr_base());
  ASSERT_EQ(owner.vgpr_base(), other.vgpr_base());
  const uint32_t s = owner.sgpr_base();
  const uint32_t v = owner.vgpr_base();
  RegisterAccess access(*owner.wf);
  RegisterAccess read(std::as_const(*owner.wf));
  (void)access.write_sgpr(s, 23);
  access.write_vgpr(v, 0, 41);
  (void)RegisterAccess(*other.wf).write_sgpr(s, 71);
  RegisterAccess(*other.wf).write_vgpr(v, 0, 97);

  InstructionComputeUnitView foreign(*other.cu, *owner.wf);
  RegisterAccess wrong(foreign);
  (void)wrong.write_sgpr(s, 42);
  wrong.write_vgpr(v, 0, 42);
  EXPECT_EQ(RegisterAccess(std::as_const(foreign)).read_sgpr(s), 0u);
  EXPECT_EQ(wrong.read_vgpr(v, 0), 0u);
  EXPECT_EQ(read.read_sgpr(s), 23u);
  EXPECT_EQ(read.read_vgpr(v, 0), 41u);
  EXPECT_EQ(RegisterAccess(*other.wf).read_sgpr(s), 71u);
  EXPECT_EQ(RegisterAccess(*other.wf).read_vgpr(v, 0), 97u);
  for (const auto *fx : {&owner, &other}) {
    EXPECT_EQ(fx->plugin->sgpr_read_wavefronts, std::vector<const Wavefront *>{fx->wf});
    EXPECT_EQ(fx->plugin->sgpr_write_wavefronts, std::vector<const Wavefront *>{fx->wf});
    EXPECT_EQ(fx->plugin->reads.size(), 1u);
    EXPECT_EQ(fx->plugin->writes.size(), 1u);
  }
  owner.cu->free_wavefront_resources(*owner.wf);
  EXPECT_EQ(read.read_sgpr(s), 0u);
  EXPECT_EQ(read.read_vgpr(v, 0), 0u);
}

TEST(RegisterAccessTest, ScalarWindowRejectsAForeignCuAndReleasedStorage) {
  Fixture owner(IsaFamily::Cdna5);
  Fixture other(IsaFamily::Cdna5);
  ASSERT_NE(owner.wf, nullptr);
  ASSERT_NE(other.wf, nullptr);
  ASSERT_EQ(owner.sgpr_base(), other.sgpr_base());
  const cdna5::Operand src(32, cdna5::OperandType::OPR_SSRC, 0);
  const cdna5::Operand dst(32, cdna5::OperandType::OPR_SDST, 0);
  RegisterAccess regs(*owner.wf);
  regs.write_scalar(dst, 23);
  RegisterAccess(*other.wf).write_scalar(dst, 71);
  InstructionComputeUnitView foreign(*other.cu, *owner.wf);
  RegisterAccess wrong(foreign);
  wrong.write_scalar(dst, 42);
  EXPECT_EQ(wrong.read_scalar(src), 0u);
  EXPECT_EQ(regs.read_scalar(src), 23u);
  EXPECT_EQ(RegisterAccess(*other.wf).read_scalar(src), 71u);
  owner.cu->free_wavefront_resources(*owner.wf);
  EXPECT_EQ(regs.read_scalar(src), 0u);
}

TEST(RegisterAccessTest, Gfx1250VbufferSingleAddressRegisterWithAndWithoutObservation) {
  Fixture fx(IsaFamily::Cdna5);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_exec(5);
  fx.cu->write_sgpr(fx.sgpr_base(), 0x1000);
  fx.cu->write_sgpr(fx.sgpr_base() + 1, 0);
  fx.cu->write_sgpr(fx.sgpr_base() + 2, 1);        // 128 bytes.
  fx.cu->write_sgpr(fx.sgpr_base() + 3, 4u << 12); // Four-byte stride.
  fx.cu->write_vgpr(fx.vgpr_base() + 1, 0, 8);
  fx.cu->write_vgpr(fx.vgpr_base() + 1, 2, 128);
  cdna5::VbufferMachineInst inst{};
  inst.soffset = cdna5::OPR_SREG_NULL;
  inst.vaddr = 1;
  for (bool indexed : {false, true}) {
    inst.idxen = indexed;
    inst.offen = !indexed;
    for (bool observed : {false, true}) {
      fx.cu->set_plugin_group(observed ? fx.plugin_group : nullptr);
      fx.plugin->reads.clear();
      fx.plugin->sgpr_reads.clear();
      VectorMemState data(GLOBAL_MEM);
      data.elem_size = 4;
      data.num_elems = 1;
      data.per_lane_addr[1] = 0xbeef;
      cdna5::mubuf_calculate_addresses(inst, *fx.wf, data);
      EXPECT_EQ(data.lane_mask, 1u);
      EXPECT_EQ(data.per_lane_addr[0], indexed ? 0x1020u : 0x1008u);
      EXPECT_EQ(data.per_lane_addr[1], 0xbeefu);
      EXPECT_EQ(data.per_lane_addr[2], 0u);
      if (observed) {
        ASSERT_EQ(fx.plugin->reads.size(), 1u);
        EXPECT_EQ(fx.plugin->reads.front().physical_reg, fx.vgpr_base() + 1);
        EXPECT_EQ(fx.plugin->reads.front().lane_mask, 5u);
        EXPECT_EQ(fx.plugin->reads.front().byte_mask, 0xfu);
        ASSERT_EQ(fx.plugin->sgpr_reads.size(), 4u);
        for (uint32_t word = 0; word < 4; ++word) {
          EXPECT_EQ(fx.plugin->sgpr_reads[word], fx.sgpr_base() + word);
        }
      }
    }
  }
}

TEST(RegisterAccessTest, Rdna4VbufferObservesDescriptorWordsInOrder) {
  Fixture fx(IsaFamily::Rdna4);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_exec(1);
  fx.cu->write_sgpr(fx.sgpr_base(), 0x1000);
  fx.cu->write_sgpr(fx.sgpr_base() + 1, 0);
  fx.cu->write_sgpr(fx.sgpr_base() + 2, 16);
  fx.cu->write_sgpr(fx.sgpr_base() + 3, (3u << 28) | (20u << 12));
  rdna4::VbufferMachineInst inst{};
  inst.soffset = rdna4::OPR_SREG_M0_NULL;
  VectorMemState data(GLOBAL_MEM);
  data.elem_size = 4;
  data.num_elems = 1;
  fx.plugin->scalar_reads.clear();
  rdna4::mubuf_calculate_addresses(inst, *fx.wf, data);
  EXPECT_EQ(data.lane_mask, 1u);
  EXPECT_EQ(data.per_lane_addr[0], 0x1000u);
  std::vector<RegisterRef> expected{{RegClass::SGPR, 1, 1},
                                    {RegClass::SGPR, 2, 1},
                                    {RegClass::SGPR, 3, 1},
                                    {RegClass::SGPR, 0, 1}};
  EXPECT_EQ(fx.plugin->scalar_reads, expected);
  expected.pop_back();
  // An invalid format or a non-buffer type suppresses the base read.
  for (uint32_t word3 : {0u, 1u << 30}) {
    fx.plugin->scalar_reads.clear();
    fx.cu->write_sgpr(fx.sgpr_base() + 3, word3);
    rdna4::mubuf_calculate_addresses(inst, *fx.wf, data);
    EXPECT_EQ(data.lane_mask, 0u);
    EXPECT_EQ(fx.plugin->scalar_reads, expected);
  }
}

// Keep the checks common while each action exercises its concrete operand overload.
void expect_rejected_access(Fixture &fx, InstructionExecutionError expected,
                            std::size_t reads_before, std::size_t scalar_reads_before,
                            uint32_t sentinel) {
  EXPECT_EQ(fx.wf->instruction_execution_error(), expected);
  EXPECT_EQ(fx.plugin->reads.size(), reads_before);
  EXPECT_EQ(fx.plugin->scalar_reads.size(), scalar_reads_before);
  EXPECT_TRUE(fx.plugin->writes.empty());
  EXPECT_TRUE(fx.plugin->scalar_writes.empty());
  // Readback is observed too, so check access events before verifying storage.
  EXPECT_EQ(fx.cu->read_vgpr(fx.vgpr_base(), 0), sentinel);
  EXPECT_EQ(fx.cu->read_vgpr(fx.vgpr_base(), 1), sentinel);
  EXPECT_EQ(fx.cu->read_sgpr(fx.sgpr_base()), sentinel);
}

template <typename OperandT>
void check_derived_operand_rejections(Fixture &fx, const IsaExecutionBackend &backend) {
  using Kind = decltype(std::declval<OperandT>().opr_type_);
  constexpr const void *operands = OperandT::full_execution_backend();
  ASSERT_EQ(backend.operand_backend, operands);
  ASSERT_TRUE(OperandT::full_execution_backend_complete());
  RegisterAccess registers(*fx.wf);
  const uint32_t sentinel = 0xA5A5A5A5u;
  fx.cu->write_vgpr(fx.vgpr_base(), 0, sentinel);
  fx.cu->write_vgpr(fx.vgpr_base(), 1, sentinel);
  fx.cu->write_sgpr(fx.sgpr_base(), sentinel);
  auto check_failure = [&](auto action, InstructionExecutionError expected) {
    fx.wf->clear_instruction_execution_error();
    const std::size_t reads_before = fx.plugin->reads.size();
    const std::size_t scalar_reads_before = fx.plugin->scalar_reads.size();
    action();
    expect_rejected_access(fx, expected, reads_before, scalar_reads_before, sentinel);
  };
  {
    ScopedIsaExecutionBackend model_scope(nullptr);
    OperandT op(32, Kind::OPR_VGPR, 0);
    EXPECT_FALSE(op.execution_backend_available());
    EXPECT_FALSE(op.supports_bulk_access());
    EXPECT_FALSE(op.decoded_whole_vgpr());
    uint32_t out[] = {sentinel, sentinel};
    const uint32_t values[] = {1, 2};
    const auto missing = InstructionExecutionError::MissingExecutionBackend;
    OperandT scalar(32, Kind::OPR_SSRC, 0);
    check_failure([&] { (void)registers.read_scalar(scalar); }, missing);
    check_failure([&] { registers.write_scalar(scalar, 1); }, missing);
    check_failure([&] { (void)registers.read_scalar64(scalar); }, missing);
    check_failure([&] { registers.write_scalar64(scalar, 1); }, missing);
    check_failure([&] { (void)registers.read_scalar(op); }, missing);
    check_failure([&] { (void)registers.read_scalar64(op); }, missing);
    check_failure([&] { (void)registers.read_lane(op, 0); }, missing);
    check_failure([&] { (void)registers.read_lane64(op, 0); }, missing);
    check_failure([&] { registers.read_chunk(op, 0, 2, out); }, missing);
    EXPECT_EQ(out[0], sentinel);
    EXPECT_EQ(out[1], sentinel);
    check_failure([&] { registers.write_scalar(op, 1); }, missing);
    check_failure([&] { registers.write_scalar64(op, 1); }, missing);
    check_failure([&] { registers.write_lane(op, 0, 1); }, missing);
    check_failure([&] { registers.write_lane64(op, 0, 1); }, missing);
    check_failure([&] { registers.write_chunk(op, 0, 2, values, 3); }, missing);
  }
  {
    ScopedIsaExecutionBackend execution_scope(&backend);
    OperandT op(32, Kind::OPR_SIMM32, 0);
    ASSERT_TRUE(op.is_writable());
    const auto unsupported = InstructionExecutionError::UnsupportedOperandValue;
    const uint32_t values[] = {1, 2};
    check_failure([&] { registers.write_lane(op, 0, 1); }, unsupported);
    check_failure([&] { registers.write_lane64(op, 0, 1); }, unsupported);
    check_failure([&] { registers.write_chunk(op, 0, 2, values, 3); }, unsupported);
  }
  fx.wf->clear_instruction_execution_error();
}

TEST(RegisterAccessTest, RelativeScalarReadsPreserveTrapTemporaryIdentity) {
  for (const auto &[arch, movrels] :
       {std::pair{rocjitsu::IsaFamily::Cdna3, 42u}, std::pair{rocjitsu::IsaFamily::Cdna4, 42u},
        std::pair{rocjitsu::IsaFamily::Rdna3, 64u}, std::pair{rocjitsu::IsaFamily::Rdna3_5, 64u}}) {
    Fixture fx(arch);
    ASSERT_NE(fx.wf, nullptr);
    auto decoder = Decoder::create(arch);
    ASSERT_TRUE(decoder);
    for (unsigned reg = 0; reg < 4; ++reg) {
      fx.wf->set_ttmp(reg, 0xabcd0000u + reg);
      fx.cu->write_sgpr(fx.sgpr_base() + reg, 0x12340000u + reg);
    }
    for (bool privileged : {false, true}) {
      fx.wf->set_in_trap_handler(privileged);
      for (uint32_t offset : {0u, 2u, 16u}) {
        fx.wf->set_m0(offset);
        for (unsigned width : {1u, 2u}) {
          SCOPED_TRACE(testing::Message() << unsigned(arch) << " privilege " << privileged << " M0 "
                                          << offset << " width " << width);
          // S_MOVRELS_B32/B64 s4 or s[4:5], ttmp0 with M0 indexing the source.
          const uint32_t word = 0xbe84006cu | ((movrels + width - 1) << 8);
          auto inst = decoder->decode_window(std::span{&word, 1});
          ASSERT_TRUE(inst.succeeded());
          ASSERT_TRUE(fx.cu->execute_instruction(inst.value().get(), *fx.wf).succeeded());
          for (unsigned i = 0; i < width; ++i) {
            const uint32_t expected = offset == 16 ? 0x12340000u + i
                                      : privileged ? 0xabcd0000u + offset + i
                                                   : 0u;
            EXPECT_EQ(fx.wf->debug_read_sgpr(4 + i), expected);
          }
        }
      }
    }
  }
}

TEST(RegisterAccessTest, Cdna3SgprTailSharesVccAndFlatScratchStorage) {
  for (unsigned requested : {8u, 16u, 24u}) {
    Fixture fx(rocjitsu::IsaFamily::Cdna3, requested);
    ASSERT_NE(fx.wf, nullptr);
    ScopedIsaExecutionBackend backend(&cdna3::execution_backend());
    auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna3);
    ASSERT_NE(decoder, nullptr);
    const unsigned vcc = requested <= 16 ? 14 : 30;
    const unsigned scratch = vcc - 4;
    fx.cu->write_sgpr(fx.sgpr_base(), 0x01234567);
    fx.cu->write_sgpr(fx.sgpr_base() + 1, 0x89abcdef);
    auto mov_pair = [&](unsigned dst, unsigned src) {
      uint32_t words[] = {0xbe800100u | (dst << 16) | src, 0};
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, words));
      ASSERT_NE(inst, nullptr);
      ASSERT_TRUE(fx.cu->execute_instruction(inst.get(), *fx.wf).succeeded());
    };
    ASSERT_NO_FATAL_FAILURE(mov_pair(vcc, 0));
    EXPECT_EQ(fx.wf->vcc(), 0x89abcdef01234567ull);
    fx.plugin->scalar_reads.clear();
    ASSERT_NO_FATAL_FAILURE(mov_pair(2, 106)); // Public observers retain the named register.
    EXPECT_EQ(fx.plugin->scalar_reads, (std::vector<RegisterRef>{{RegClass::VCC, 0, 2}}));
    EXPECT_EQ(fx.wf->debug_read_sgpr(2), 0x01234567u);
    fx.plugin->scalar_writes.clear();
    ASSERT_NO_FATAL_FAILURE(mov_pair(106, 129)); // Write inline integer 1 to VCC.
    EXPECT_EQ(fx.plugin->scalar_writes, (std::vector<RegisterRef>{{RegClass::VCC, 0, 2}}));
    EXPECT_EQ(fx.wf->debug_read_sgpr(vcc), 1u);
    EXPECT_EQ(fx.wf->debug_read_sgpr(vcc + 1), 0u);
    ASSERT_NO_FATAL_FAILURE(mov_pair(scratch, 0));
    EXPECT_EQ(fx.wf->scratch_base(), 0x89abcdef01234567ull);
    fx.plugin->scalar_reads.clear();
    ASSERT_NO_FATAL_FAILURE(mov_pair(2, 102));
    EXPECT_EQ(fx.plugin->scalar_reads, (std::vector<RegisterRef>{{RegClass::FLAT_SCRATCH, 0, 2}}));
    fx.wf->set_scratch_base(0xabcdef0123456789ull);
    EXPECT_EQ(fx.wf->debug_read_sgpr(scratch), 0x23456789u);
    EXPECT_EQ(fx.wf->debug_read_sgpr(scratch + 1), 0xabcdef01u);

    // Scalar-memory completion reaches the same physical register as VALU/SALU.
    fx.l2.set_backing_memory(&fx.gpu_mem);
    fx.wf->debug_write_sgpr(0, 0x1000);
    fx.wf->debug_write_sgpr(1, 0);
    fx.gpu_mem.write32(0x1000, 0xaabbccdd);
    auto words = cdna3::build_smem(0, {.sdata = static_cast<uint8_t>(vcc), .imm = 1});
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    ASSERT_TRUE(fx.cu->execute_instruction(inst.get(), *fx.wf).succeeded());
    ScalarMemPipeline pipe(&fx.cu->l1_scalar());
    ASSERT_EQ(pipe.issue(inst.release(), *fx.wf), VmAccessOutcome::Complete);
    EXPECT_EQ(fx.wf->vcc(), 0xaabbccddull);
  }
}

TEST(RegisterAccessTest, DerivedOperandRejectionsRetainFailureWithoutAccessOrObservation) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  {
    SCOPED_TRACE("cdna1");
    ASSERT_NO_FATAL_FAILURE(
        check_derived_operand_rejections<cdna1::Operand>(fx, cdna1::execution_backend()));
  }
  {
    SCOPED_TRACE("cdna2");
    ASSERT_NO_FATAL_FAILURE(
        check_derived_operand_rejections<cdna2::Operand>(fx, cdna2::execution_backend()));
  }
  {
    SCOPED_TRACE("cdna3");
    ASSERT_NO_FATAL_FAILURE(
        check_derived_operand_rejections<cdna3::Operand>(fx, cdna3::execution_backend()));
  }
  {
    SCOPED_TRACE("cdna4");
    ASSERT_NO_FATAL_FAILURE(
        check_derived_operand_rejections<cdna4::Operand>(fx, cdna4::execution_backend()));
  }
  {
    SCOPED_TRACE("cdna5");
    ASSERT_NO_FATAL_FAILURE(
        check_derived_operand_rejections<cdna5::Operand>(fx, cdna5::execution_backend()));
  }
  {
    SCOPED_TRACE("rdna1");
    ASSERT_NO_FATAL_FAILURE(
        check_derived_operand_rejections<rdna1::Operand>(fx, rdna1::execution_backend()));
  }
  {
    SCOPED_TRACE("rdna2");
    ASSERT_NO_FATAL_FAILURE(
        check_derived_operand_rejections<rdna2::Operand>(fx, rdna2::execution_backend()));
  }
  {
    SCOPED_TRACE("rdna3");
    ASSERT_NO_FATAL_FAILURE(
        check_derived_operand_rejections<rdna3::Operand>(fx, rdna3::execution_backend()));
  }
  {
    SCOPED_TRACE("rdna3_5");
    ASSERT_NO_FATAL_FAILURE(
        check_derived_operand_rejections<rdna3_5::Operand>(fx, rdna3_5::execution_backend()));
  }
  {
    SCOPED_TRACE("rdna4");
    ASSERT_NO_FATAL_FAILURE(
        check_derived_operand_rejections<rdna4::Operand>(fx, rdna4::execution_backend()));
  }
}

TEST(RegisterAccessTest, ExecutionCallbackRejectsLateMissingBackendDelegateBeforeEffects) {
  for (bool descriptor_only : {false, true}) {
    for (bool destination : {false, true}) {
      SCOPED_TRACE(destination ? "destination" : "source");
      SCOPED_TRACE(descriptor_only ? "descriptor-only" : "missing backend");
      Fixture fx;
      ASSERT_NE(fx.wf, nullptr);
      constexpr uint32_t word = 0x7E000301u; // v_mov_b32 v0, v1
      DecodeResult result = cdna4::Decoder::decode(&word, {});
      ASSERT_TRUE(result.succeeded());
      std::unique_ptr<Instruction> instruction = std::move(result).value();
      ASSERT_NE(instruction->execute, nullptr);
      auto *operand = const_cast<Operand *>(destination ? instruction->dst_operand(0)
                                                        : instruction->src_operand(0));
      ASSERT_NE(operand, nullptr);
      std::optional<cdna4::Operand> missing;
      {
        ScopedIsaExecutionBackend model_scope(nullptr);
        missing.emplace(32, cdna4::OperandType::OPR_VGPR, 1);
      }
      Operand descriptor(32, 1);
      Operand *delegate = descriptor_only ? &descriptor : &*missing;
      cdna4::Operand intermediate(32, cdna4::OperandType::OPR_VGPR, 1);
      for (uint32_t lane = 0; lane < 64; ++lane) {
        fx.cu->write_vgpr(fx.vgpr_base(), lane, 0xA5A5A5A5u);
      }
      {
        ScopedOperandDelegate inner(intermediate, delegate);
        ScopedOperandDelegate outer(*operand, &intermediate);
        instruction->execute(*instruction, fx.wf);
        EXPECT_EQ(fx.wf->instruction_execution_error(),
                  InstructionExecutionError::MissingExecutionBackend);
        EXPECT_TRUE(fx.plugin->reads.empty());
        EXPECT_TRUE(fx.plugin->writes.empty());
        for (uint32_t lane = 0; lane < 64; ++lane) {
          EXPECT_EQ(fx.cu->read_vgpr(fx.vgpr_base(), lane), 0xA5A5A5A5u);
        }
      }
      EXPECT_EQ(operand->delegate(), nullptr);
      EXPECT_EQ(intermediate.delegate(), nullptr);
      EXPECT_EQ(current_isa_operand_backend(), cdna4::execution_backend().operand_backend);
      EXPECT_FALSE(ScopedOperandDelegate::active());
      fx.wf->clear_instruction_execution_error();
      fx.cu->write_vgpr(fx.vgpr_base() + 1, 0, 0x12345678u);
      instruction->execute(*instruction, fx.wf);
      EXPECT_EQ(fx.wf->instruction_execution_error(), InstructionExecutionError::None);
      EXPECT_EQ(fx.cu->read_vgpr(fx.vgpr_base(), 0), 0x12345678u);
      EXPECT_FALSE(fx.plugin->reads.empty());
      EXPECT_FALSE(fx.plugin->writes.empty());
    }
  }
}

#ifdef __linux__
TEST(RegisterAccessTest, ModuleBindingRejectsMissingBackendBeforeEffects) {
  std::error_code error;
  const std::filesystem::path executable = std::filesystem::read_symlink("/proc/self/exe", error);
  ASSERT_FALSE(error) << error.message();
  const std::filesystem::path module_path =
      executable.parent_path() / RJ_OPERAND_DELEGATE_PROBE_MODULE;
  void *module = dlopen(module_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  ASSERT_NE(module, nullptr) << dlerror();
  using Probe = void (*)(Operand *, Operand *, void *, void (*)(void *, bool));
  auto probe = reinterpret_cast<Probe>(dlsym(module, "rj_probe_operand_delegate"));
  ASSERT_NE(probe, nullptr) << dlerror();
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  constexpr uint32_t word = 0x7E000301u; // v_mov_b32 v0, v1
  DecodeResult result = cdna4::Decoder::decode(&word, {});
  ASSERT_TRUE(result.succeeded());
  std::unique_ptr<Instruction> instruction = std::move(result).value();
  std::optional<cdna4::Operand> missing;
  {
    ScopedIsaExecutionBackend model_scope(nullptr);
    missing.emplace(32, cdna4::OperandType::OPR_VGPR, 1);
  }
  for (uint32_t lane = 0; lane < 64; ++lane) {
    fx.cu->write_vgpr(fx.vgpr_base(), lane, 0xA5A5A5A5u);
  }
  struct Context {
    Instruction *instruction;
    Wavefront *wave;
  } context{instruction.get(), fx.wf};
  probe(const_cast<Operand *>(instruction->src_operand(0)), &*missing, &context,
        [](void *opaque, bool module_active) {
          EXPECT_TRUE(module_active);
          EXPECT_TRUE(ScopedOperandDelegate::active());
          auto &context = *static_cast<Context *>(opaque);
          context.instruction->execute(*context.instruction, context.wave);
        });
  EXPECT_EQ(fx.wf->instruction_execution_error(),
            InstructionExecutionError::MissingExecutionBackend);
  EXPECT_TRUE(fx.plugin->reads.empty());
  EXPECT_TRUE(fx.plugin->writes.empty());
  for (uint32_t lane = 0; lane < 64; ++lane) {
    EXPECT_EQ(fx.cu->read_vgpr(fx.vgpr_base(), lane), 0xA5A5A5A5u);
  }
  EXPECT_EQ(instruction->src_operand(0)->delegate(), nullptr);
  EXPECT_FALSE(ScopedOperandDelegate::active());
  EXPECT_EQ(dlclose(module), 0);
}
#endif

TEST(RegisterAccessTest, ScopedOperandDelegateRestoresNestedBindings) {
  EXPECT_FALSE(ScopedOperandDelegate::active());
  Operand source(32, 1);
  Operand previous(32, 2);
  Operand staged(32, 3);

  {
    ScopedOperandDelegate previous_binding(source, &previous);
    EXPECT_EQ(source.delegate(), &previous);
    EXPECT_TRUE(ScopedOperandDelegate::active());
    bool helper_has_binding = true;
    std::thread helper([&] { helper_has_binding = ScopedOperandDelegate::active(); });
    helper.join();
    EXPECT_FALSE(helper_has_binding);

    const auto *original_backend = current_isa_operand_backend();
    {
      ScopedIsaExecutionBackend scope(&cdna5::execution_backend());
      EXPECT_TRUE(ScopedOperandDelegate::active());
      ScopedOperandDelegate binding(source, &staged);
      EXPECT_EQ(source.delegate(), &staged);
      EXPECT_EQ(current_isa_operand_backend(), cdna5::execution_backend().operand_backend);
    }
    EXPECT_EQ(current_isa_operand_backend(), original_backend);
    EXPECT_EQ(source.delegate(), &previous);
    EXPECT_TRUE(ScopedOperandDelegate::active());
  }
  EXPECT_EQ(source.delegate(), nullptr);
  EXPECT_FALSE(ScopedOperandDelegate::active());

  {
    ScopedOperandDelegate no_binding(source, nullptr);
    EXPECT_EQ(source.delegate(), nullptr);
    EXPECT_FALSE(ScopedOperandDelegate::active());
  }
}

TEST(RegisterAccessTest, SdwaStageSourceObservesAndSelectsActiveBytes) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_exec(0b0101);

  constexpr uint32_t logical_vgpr = 6;
  const uint32_t physical_vgpr = fx.vgpr_base() + logical_vgpr;
  fx.cu->write_vgpr(physical_vgpr, 0, 0x11223380u);
  fx.cu->write_vgpr(physical_vgpr, 1, 0x44556681u);
  fx.cu->write_vgpr(physical_vgpr, 2, 0x7788997Fu);
  fx.cu->write_vgpr(physical_vgpr, 3, 0xAABBCC82u);

  cdna4::Operand source(32, cdna4::OperandType::OPR_SRC_VGPR, 256 + logical_vgpr);
  std::optional<StagedOperand> storage;
  sdwa::stage_source(source, sdwa::BYTE_0, /*sign_extend=*/true, /*negate=*/false,
                     /*absolute=*/false, sdwa::SourceModifierFormat::NONE, storage, *fx.wf);

  ASSERT_TRUE(storage.has_value());
  EXPECT_TRUE(storage->execution_backend_available());
  ASSERT_EQ(fx.plugin->reads.size(), 1u);
  EXPECT_EQ(fx.plugin->reads[0].physical_reg, physical_vgpr);
  EXPECT_EQ(fx.plugin->reads[0].lane_mask, 0b0101u);
  EXPECT_EQ(fx.plugin->reads[0].byte_mask, 0b0001u);

  auto staged = RegisterAccess(*fx.wf).read_operand(*storage, 0b1111);
  EXPECT_EQ(staged.lane(0), 0xFFFFFF80u);
  EXPECT_EQ(staged.lane(1), 0u);
  EXPECT_EQ(staged.lane(2), 0x0000007Fu);
  EXPECT_EQ(staged.lane(3), 0u);

  sdwa::stage_source(source, sdwa::DWORD, /*sign_extend=*/false, /*negate=*/false,
                     /*absolute=*/false, sdwa::SourceModifierFormat::NONE, storage, *fx.wf);
  EXPECT_FALSE(storage.has_value());
}

TEST(RegisterAccessTest, SdwaStageSourceAppliesModifiersInSemanticFloatWidth) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_exec(1);

  constexpr uint32_t logical_vgpr = 6;
  const uint32_t physical_vgpr = fx.vgpr_base() + logical_vgpr;
  cdna4::Operand source(32, cdna4::OperandType::OPR_SRC_VGPR, 256 + logical_vgpr);
  std::optional<StagedOperand> storage;

  fx.cu->write_vgpr(physical_vgpr, 0, std::bit_cast<uint32_t>(-2.0f));
  sdwa::stage_source(source, sdwa::DWORD, /*sign_extend=*/false, /*negate=*/false,
                     /*absolute=*/true, sdwa::SourceModifierFormat::F32, storage, *fx.wf);
  ASSERT_TRUE(storage.has_value());
  EXPECT_EQ(RegisterAccess(*fx.wf).read_operand(*storage, 1).lane(0),
            std::bit_cast<uint32_t>(2.0f));
  ASSERT_EQ(fx.plugin->reads.size(), 1u);
  EXPECT_EQ(fx.plugin->reads[0].byte_mask, ExecutionPlugin::kFullByteMask);

  fx.plugin->reads.clear();
  sdwa::stage_source(source, sdwa::DWORD, /*sign_extend=*/false, /*negate=*/true,
                     /*absolute=*/true, sdwa::SourceModifierFormat::F32, storage, *fx.wf);
  ASSERT_TRUE(storage.has_value());
  EXPECT_EQ(RegisterAccess(*fx.wf).read_operand(*storage, 1).lane(0),
            std::bit_cast<uint32_t>(-2.0f));

  fx.plugin->reads.clear();
  fx.cu->write_vgpr(physical_vgpr, 0, 0xC000'BEEFu);
  sdwa::stage_source(source, sdwa::WORD_1, /*sign_extend=*/false, /*negate=*/false,
                     /*absolute=*/true, sdwa::SourceModifierFormat::F16, storage, *fx.wf);
  ASSERT_TRUE(storage.has_value());
  EXPECT_EQ(RegisterAccess(*fx.wf).read_operand(*storage, 1).lane(0), 0x4000u);
  ASSERT_EQ(fx.plugin->reads.size(), 1u);
  EXPECT_EQ(fx.plugin->reads[0].byte_mask, ExecutionPlugin::kHighHalfByteMask);

  fx.plugin->reads.clear();
  fx.cu->write_vgpr(physical_vgpr, 0, 0x4000'BEEFu);
  sdwa::stage_source(source, sdwa::WORD_1, /*sign_extend=*/false, /*negate=*/true,
                     /*absolute=*/false, sdwa::SourceModifierFormat::F16, storage, *fx.wf);
  ASSERT_TRUE(storage.has_value());
  EXPECT_EQ(RegisterAccess(*fx.wf).read_operand(*storage, 1).lane(0), 0xC000u);

  fx.plugin->reads.clear();
  sdwa::stage_source(source, sdwa::WORD_1, /*sign_extend=*/false, /*negate=*/true,
                     /*absolute=*/true, sdwa::SourceModifierFormat::NONE, storage, *fx.wf);
  ASSERT_TRUE(storage.has_value());
  EXPECT_EQ(RegisterAccess(*fx.wf).read_operand(*storage, 1).lane(0), 0x4000u);
}

TEST(RegisterAccessTest, UnobservedScalarReadReturnsStorageWithoutObservation) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  fx.cu->write_sgpr(fx.sgpr_base() + 5, 0x1234'5678u);
  fx.wf->set_ttmp(2, 0x9ABC'DEF0u);
  fx.wf->set_vcc_raw(0x0BAD'F00D'0000'0001ull);

  const RegisterAccess regs(*fx.wf);
  const ScalarRegisterRange sgprs{ScalarRegisterStorage::SGPR, /*index=*/4, /*width=*/2};
  const ScalarRegisterRange ttmp{ScalarRegisterStorage::TTMP, /*index=*/2, /*width=*/1};
  const ScalarRegisterRange vcc{ScalarRegisterStorage::VCC, /*index=*/0, /*width=*/2};
  EXPECT_EQ(regs.read_scalar_unobserved(sgprs, /*offset=*/1),
            std::optional<uint32_t>{0x1234'5678u});
  EXPECT_EQ(regs.read_scalar_unobserved(ttmp), std::optional<uint32_t>{0x9ABC'DEF0u});
  EXPECT_EQ(regs.read_scalar_unobserved(vcc, /*offset=*/1), std::optional<uint32_t>{0x0BAD'F00Du});
  EXPECT_EQ(regs.read_scalar_unobserved(ttmp, /*offset=*/1), std::nullopt);

  EXPECT_TRUE(fx.plugin->sgpr_reads.empty());
  EXPECT_TRUE(fx.plugin->scalar_reads.empty());
}

// VCC and FLAT_SCRATCH read the same through the unobserved path as through
// the wave's accessors, whether they alias physical SGPRs (CDNA3, when inside
// the wave's SGPR block) or are wave state (CDNA5, or past the block). M0 and
// EXEC read from the wave.
TEST(RegisterAccessTest, UnobservedScalarReadMatchesWaveScalarState) {
  struct Case {
    rocjitsu::IsaFamily arch;
    uint32_t requested_sgprs;
    bool vcc_backed;
    bool scratch_backed;
  };
  // CDNA3 places VCC at alias_end - 2 and FLAT_SCRATCH at alias_end - 6. With
  // 104 requested SGPRs, alias_end is 108, so VCC (s106) is past the 104-SGPR
  // block and FLAT_SCRATCH (s102) is inside it.
  for (const Case test : {Case{rocjitsu::IsaFamily::Cdna3, 32, true, true},
                          Case{rocjitsu::IsaFamily::Cdna3, kSgprsPerWave, false, true},
                          Case{rocjitsu::IsaFamily::Cdna5, kSgprsPerWave, false, false}}) {
    SCOPED_TRACE(test.arch);
    SCOPED_TRACE(test.requested_sgprs);
    Fixture fx(test.arch, test.requested_sgprs);
    ASSERT_NE(fx.wf, nullptr);
    constexpr uint64_t kVcc = 0x0BAD'F00D'1234'5678ull;
    constexpr uint64_t kScratch = 0x0000'7FFF'9ABC'DEF0ull;
    fx.wf->set_vcc_raw(kVcc);
    fx.wf->set_scratch_base(kScratch);
    fx.wf->set_m0(0x5555'AAAAu);
    ASSERT_EQ(fx.wf->vcc(), kVcc);
    ASSERT_EQ(fx.wf->scratch_base(), kScratch);
    if (test.arch == rocjitsu::IsaFamily::Cdna3) {
      const uint32_t end = cdna3::sgpr_alias_end(test.requested_sgprs);
      EXPECT_EQ(fx.cu->read_sgpr_storage(fx.sgpr_base() + cdna3::vcc_base(end)) == 0x1234'5678u,
                test.vcc_backed);
      EXPECT_EQ(fx.cu->read_sgpr_storage(fx.sgpr_base() + cdna3::flat_scratch_base(end)) ==
                    0x9ABC'DEF0u,
                test.scratch_backed);
    }

    const RegisterAccess regs(*fx.wf);
    const ScalarRegisterRange vcc{ScalarRegisterStorage::VCC, /*index=*/0, /*width=*/2};
    const ScalarRegisterRange scratch{ScalarRegisterStorage::FLAT_SCRATCH, /*index=*/0,
                                      /*width=*/2};
    const ScalarRegisterRange m0{ScalarRegisterStorage::M0, /*index=*/0, /*width=*/1};
    const ScalarRegisterRange exec{ScalarRegisterStorage::EXEC, /*index=*/0, /*width=*/2};
    EXPECT_EQ(regs.read_scalar_unobserved(vcc), std::optional<uint32_t>{0x1234'5678u});
    EXPECT_EQ(regs.read_scalar_unobserved(vcc, /*offset=*/1),
              std::optional<uint32_t>{0x0BAD'F00Du});
    EXPECT_EQ(regs.read_scalar_unobserved(scratch), std::optional<uint32_t>{0x9ABC'DEF0u});
    EXPECT_EQ(regs.read_scalar_unobserved(scratch, /*offset=*/1),
              std::optional<uint32_t>{0x0000'7FFFu});
    EXPECT_EQ(regs.read_scalar_unobserved(m0), std::optional<uint32_t>{0x5555'AAAAu});
    EXPECT_EQ(regs.read_scalar_unobserved(exec),
              std::optional<uint32_t>{static_cast<uint32_t>(fx.wf->exec_raw())});
    EXPECT_EQ(regs.read_scalar_unobserved(exec, /*offset=*/1),
              std::optional<uint32_t>{static_cast<uint32_t>(fx.wf->exec_raw() >> 32)});
    EXPECT_TRUE(fx.plugin->sgpr_reads.empty());
    EXPECT_TRUE(fx.plugin->scalar_reads.empty());
  }
}

// An SGPR range the wave does not own is not read, as an unowned write is
// dropped by write_scalar_unobserved(), even when the neighbouring wave holds a
// nonzero value there.
TEST(RegisterAccessTest, UnobservedScalarReadRejectsUnownedSgprs) {
  Fixture fx(rocjitsu::IsaFamily::Cdna4, kSgprsPerWave, /*wavefront_slots=*/2);
  ASSERT_NE(fx.wf, nullptr);
  auto *adjacent_wave = fx.cu->dispatch_wf(/*wg_id=*/1, /*pc=*/0, kSgprsPerWave, kVgprsPerWave);
  ASSERT_NE(adjacent_wave, nullptr);
  constexpr uint32_t kAdjacentSentinel = 0x1234'5678u;
  fx.cu->write_sgpr(adjacent_wave->sgpr_alloc().base, kAdjacentSentinel);

  const RegisterAccess regs(*fx.wf);
  const auto offset = static_cast<uint16_t>(adjacent_wave->sgpr_alloc().base - fx.sgpr_base());
  const ScalarRegisterRange neighbour{ScalarRegisterStorage::SGPR, offset, /*width=*/1};
  EXPECT_EQ(fx.cu->read_sgpr_storage(adjacent_wave->sgpr_alloc().base), kAdjacentSentinel);
  EXPECT_EQ(regs.read_scalar_unobserved(neighbour), std::nullopt);
  EXPECT_TRUE(fx.plugin->sgpr_reads.empty());
}

TEST(RegisterAccessTest, ReadRegionObservesAllRegistersAndReturnsLaneSpans) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  uint32_t base = fx.vgpr_base();
  fx.cu->write_vgpr(base + 3, 0, 0x1111u);
  fx.cu->write_vgpr(base + 3, 5, 0x3333u);
  fx.cu->write_vgpr(base + 4, 0, 0x2222u);
  fx.cu->write_vgpr(base + 4, 5, 0x4444u);

  RegisterAccess regs(*fx.cu);
  auto region = regs.read_vgpr_region(base + 3, /*reg_count=*/2, /*lane_mask=*/0x21,
                                      /*byte_mask=*/0xF);

  ASSERT_EQ(fx.plugin->reads.size(), 2u);
  EXPECT_EQ(fx.plugin->reads[0].physical_reg, base + 3);
  EXPECT_EQ(fx.plugin->reads[0].lane_mask, 0x21u);
  EXPECT_EQ(fx.plugin->reads[0].byte_mask, 0xFu);
  EXPECT_EQ(fx.plugin->reads[1].physical_reg, base + 4);
  EXPECT_EQ(fx.plugin->reads[1].lane_mask, 0x21u);
  EXPECT_EQ(fx.plugin->reads[1].byte_mask, 0xFu);

  auto lanes0 = region.lanes(0);
  auto lanes1 = region.lanes(1);
  ASSERT_TRUE(lanes0.succeeded());
  ASSERT_TRUE(lanes1.succeeded());
  EXPECT_EQ(lanes0.value()[0], 0x1111u);
  EXPECT_EQ(lanes0.value()[5], 0x3333u);
  EXPECT_EQ(lanes1.value()[0], 0x2222u);
  EXPECT_EQ(lanes1.value()[5], 0x4444u);
}

TEST(RegisterAccessTest, ReadRegionCopiesDwordsToLaneMajorStorage) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  const uint32_t base = fx.vgpr_base() + 3;
  constexpr uint64_t lane_mask = (uint64_t{1} << 1) | (uint64_t{1} << 5);
  for (uint32_t reg = 0; reg < 4; ++reg) {
    fx.cu->write_vgpr(base + reg, 1, 0x1000u + reg);
    fx.cu->write_vgpr(base + reg, 5, 0x5000u + reg);
  }

  std::array<uint8_t, 64 * 4 * sizeof(uint32_t)> bytes{};
  bytes.fill(0xAA);
  auto region = RegisterAccess(*fx.wf).read_vgpr_region(base, 4, lane_mask);
  ASSERT_TRUE((region.copy_dwords_lane_major(bytes, lane_mask)).succeeded());

  ASSERT_EQ(fx.plugin->reads.size(), 4u);
  for (uint32_t reg = 0; reg < 4; ++reg) {
    EXPECT_EQ(fx.plugin->reads[reg].physical_reg, base + reg);
    EXPECT_EQ(fx.plugin->reads[reg].lane_mask, lane_mask);
    uint32_t lane1 = 0;
    uint32_t lane5 = 0;
    std::memcpy(&lane1, bytes.data() + (1 * 4 + reg) * sizeof(uint32_t), sizeof(lane1));
    std::memcpy(&lane5, bytes.data() + (5 * 4 + reg) * sizeof(uint32_t), sizeof(lane5));
    EXPECT_EQ(lane1, 0x1000u + reg);
    EXPECT_EQ(lane5, 0x5000u + reg);
  }
  const std::span<const uint8_t> masked_lane(bytes.data() + 3 * 4 * sizeof(uint32_t),
                                             4 * sizeof(uint32_t));
  EXPECT_TRUE(std::ranges::all_of(masked_lane, [](uint8_t byte) { return byte == 0xAA; }));
}

// GCC 14+ inlines copy_dwords_lane_major and flags the memcpy as out-of-bounds,
// not realizing the bounds guard makes it unreachable. Suppress the false positive.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Warray-bounds"
#pragma GCC diagnostic ignored "-Wstringop-overflow"
#endif
TEST(RegisterAccessTest, ReadRegionRejectsInvalidLaneMajorCopyBounds) {
  Fixture fx(rocjitsu::IsaFamily::Cdna4, kSgprsPerWave, /*wavefront_slots=*/1, kVgprsPerWave,
             /*wave_size=*/32);
  ASSERT_NE(fx.wf, nullptr);
  ASSERT_EQ(fx.wf->wf_size(), 32u);

  constexpr uint32_t reg_count = 4;
  constexpr uint64_t lane_mask = uint64_t{1} << 1;
  auto region = RegisterAccess(*fx.wf).read_vgpr_region(fx.vgpr_base(), reg_count, lane_mask);
  std::array<uint8_t, 32 * reg_count * sizeof(uint32_t)> bytes;
  bytes.fill(0xA5);
  const auto original = bytes;
  const auto read_count = fx.plugin->reads.size();

  fx.wf->clear_instruction_execution_error();
  EXPECT_TRUE((region.copy_dwords_lane_major(std::span(bytes).first(bytes.size() - 1), lane_mask))
                  .failed());
  EXPECT_EQ(fx.wf->instruction_execution_error(), InstructionExecutionError::InvalidRegisterAccess);
  EXPECT_EQ(bytes, original);
  EXPECT_EQ(fx.plugin->reads.size(), read_count);
  fx.wf->clear_instruction_execution_error();
  EXPECT_TRUE((region.copy_dwords_lane_major(bytes, uint64_t{1} << 32)).failed());
  EXPECT_EQ(fx.wf->instruction_execution_error(), InstructionExecutionError::InvalidRegisterAccess);
  EXPECT_EQ(bytes, original);
  EXPECT_EQ(fx.plugin->reads.size(), read_count);
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

TEST(RegisterAccessTest, ReadRegionTraversesAndCopiesLogicalRegisterRange) {
  for (const auto arch : {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Cdna5}) {
    Fixture fx(arch);
    ASSERT_NE(fx.wf, nullptr);
    SCOPED_TRACE(arch);

    const uint32_t wf_size = fx.wf->wf_size();
    constexpr uint32_t reg_count = 64;
    const uint32_t physical_base = fx.vgpr_base() + 7;
    fx.cu->write_vgpr(physical_base, 3, 0x11112222u);
    fx.cu->write_vgpr(physical_base + reg_count / 2, 3, 0x33334444u);
    fx.cu->write_vgpr(physical_base + reg_count - 1, 3, 0x55556666u);

    RegisterAccess regs(*fx.cu);
    auto region = regs.read_vgpr_region(physical_base, reg_count,
                                        /*lane_mask=*/uint64_t{1} << 3);

    std::vector<uint32_t> copied(static_cast<size_t>(reg_count) * wf_size);
    ASSERT_TRUE((region.copy_to(copied)).succeeded());
    EXPECT_EQ(copied[3], 0x11112222u);
    EXPECT_EQ(copied[(reg_count / 2) * wf_size + 3], 0x33334444u);
    EXPECT_EQ(copied[(reg_count - 1) * wf_size + 3], 0x55556666u);

    uint32_t relative_reg = 0;
    const auto visitor = [&](std::span<const uint32_t> lanes) {
      EXPECT_EQ(lanes[3], copied[static_cast<size_t>(relative_reg) * wf_size + 3]);
      ++relative_reg;
    };
    ASSERT_TRUE(region.for_each(visitor).succeeded());
    EXPECT_EQ(relative_reg, reg_count);
  }
}

TEST(RegisterAccessTest, PartialByteReadRegionMasksReturnedValues) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  uint32_t reg = fx.vgpr_base() + 5;
  fx.cu->write_vgpr(reg, 3, 0xAABBCCDDu);

  RegisterAccess regs(*fx.cu);
  auto region = regs.read_vgpr_region(reg, /*reg_count=*/1, /*lane_mask=*/1u << 3,
                                      /*byte_mask=*/0b0110);

  ASSERT_EQ(fx.plugin->reads.size(), 1u);
  EXPECT_EQ(fx.plugin->reads[0].byte_mask, 0b0110);
  EXPECT_EQ(region.lane(/*relative_reg=*/0, /*lane=*/3), 0x00BBCC00u);
  fx.wf->clear_instruction_execution_error();
  EXPECT_TRUE((region.lanes()).failed());
  EXPECT_EQ(fx.wf->instruction_execution_error(), InstructionExecutionError::InvalidRegisterAccess);
}

TEST(RegisterAccessTest, WriteRegionObservesWritesAndHonorsLaneMask) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  uint32_t base = fx.vgpr_base();
  for (uint32_t lane = 0; lane < fx.wf->wf_size(); ++lane) {
    fx.cu->write_vgpr(base + 7, lane, 0xAAAA0000u | lane);
  }

  RegisterAccess regs(*fx.cu);
  auto region = regs.write_vgpr_region(base + 7, /*reg_count=*/1, /*lane_mask=*/0x5);
  region.set_lane(/*relative_reg=*/0, /*lane=*/0, 0x100u);
  region.set_lane(/*relative_reg=*/0, /*lane=*/1, 0x200u);
  region.set_lane(/*relative_reg=*/0, /*lane=*/2, 0x300u);

  EXPECT_TRUE(fx.plugin->reads.empty());
  ASSERT_EQ(fx.plugin->writes.size(), 1u);
  EXPECT_EQ(fx.plugin->writes[0].physical_reg, base + 7);
  EXPECT_EQ(fx.plugin->writes[0].lane_mask, 0x5u);
  EXPECT_EQ(fx.plugin->writes[0].byte_mask, 0xFu);
  EXPECT_EQ(fx.cu->read_vgpr(base + 7, 0), 0x100u);
  EXPECT_EQ(fx.cu->read_vgpr(base + 7, 1), 0xAAAA0001u);
  EXPECT_EQ(fx.cu->read_vgpr(base + 7, 2), 0x300u);
}

TEST(RegisterAccessTest, WriteRegionStoresOnlyObservedBytes) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  uint32_t reg = fx.vgpr_base() + 8;
  fx.cu->write_vgpr(reg, 3, 0xAABBCCDDu);

  RegisterAccess regs(*fx.cu);
  auto region = regs.write_vgpr_region(reg, /*reg_count=*/1, /*lane_mask=*/1u << 3,
                                       /*byte_mask=*/0b0110);
  region.set_lane(/*relative_reg=*/0, /*lane=*/3, 0x11223344u);

  EXPECT_TRUE(fx.plugin->reads.empty());
  ASSERT_EQ(fx.plugin->writes.size(), 1u);
  EXPECT_EQ(fx.plugin->writes[0].lane_mask, 1u << 3);
  EXPECT_EQ(fx.plugin->writes[0].byte_mask, 0b0110);
  EXPECT_EQ(fx.cu->read_vgpr(reg, 3), 0xAA2233DDu);
}

TEST(RegisterAccessTest, WriteRegionSetLanesMatchesScalarWritesAndObservesEachRegisterOnce) {
  for (uint32_t wave_size : {32u, 64u}) {
    Fixture fx(rocjitsu::IsaFamily::Rdna4, kSgprsPerWave, 1, kVgprsPerWave, wave_size);
    ASSERT_NE(fx.wf, nullptr);
    const uint64_t full_mask = util::mask<uint64_t>(static_cast<int>(wave_size));
    const uint32_t bulk_base = fx.vgpr_base() + 31;
    const uint32_t scalar_base = fx.vgpr_base() + 63;
    std::vector<uint32_t> values(wave_size);
    for (uint32_t lane = 0; lane < wave_size; ++lane) {
      values[lane] = 0x12345600u + lane;
    }

    RegisterAccess regs(*fx.wf);
    for (uint64_t mask : {uint64_t{0}, full_mask, full_mask & uint64_t{0xaaaaaaaaaaaaaaaa},
                          uint64_t{1} << (wave_size - 1)}) {
      for (uint8_t byte_mask = 0; byte_mask < 16; ++byte_mask) {
        for (uint32_t reg = 0; reg < 2; ++reg) {
          for (uint32_t lane = 0; lane < wave_size; ++lane) {
            fx.cu->write_vgpr(bulk_base + reg, lane, 0xAABBCC00u + lane);
            fx.cu->write_vgpr(scalar_base + reg, lane, 0xAABBCC00u + lane);
          }
        }
        fx.plugin->writes.clear();
        auto bulk = regs.write_vgpr_region(bulk_base, 2, mask, byte_mask);
        bulk.set_lanes(0, values);
        bulk.set_lanes(1, values);
        ASSERT_EQ(fx.plugin->writes.size(), mask && byte_mask ? 2u : 0u);
        for (const auto &event : fx.plugin->writes) {
          EXPECT_EQ(event.lane_mask, mask);
          EXPECT_EQ(event.byte_mask, byte_mask);
        }
        EXPECT_TRUE(fx.plugin->reads.empty());

        auto scalar = regs.write_vgpr_region(scalar_base, 2, mask, byte_mask);
        for (uint32_t reg = 0; reg < 2; ++reg) {
          for (uint32_t lane = 0; lane < wave_size; ++lane) {
            scalar.set_lane(reg, lane, values[lane]);
            EXPECT_EQ(fx.cu->read_vgpr_storage(bulk_base + reg, lane),
                      fx.cu->read_vgpr_storage(scalar_base + reg, lane));
          }
        }
      }
    }
  }
}

TEST(RegisterAccessTest, WriteRegionSetLanesSnapshotsOverlappingInput) {
  Fixture fx(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(fx.wf, nullptr);
  ASSERT_EQ(fx.wf->wf_size(), 32u);
  const uint32_t reg = fx.vgpr_base() + 7;
  const auto storage_of = [&](uint32_t r) {
    return reinterpret_cast<const uint32_t *>(std::as_const(*fx.cu).raw_vgpr_data(r));
  };
  const auto seed = [](int32_t word) {
    return word < 0 ? 0xCCDD0000u + static_cast<uint32_t>(64 + word)
                    : 0xAABB0000u + static_cast<uint32_t>(word);
  };
  RegisterAccess regs(*fx.wf);
  // A source one word after the destination is read before the forward store
  // loop reaches it. A source one word before is overwritten by the previous
  // lane's store, so a masked store that reads the source directly fails.
  for (int32_t offset : {1, -1}) {
    for (uint64_t mask : {0xffffffffULL, 0xaaaaaaaaULL}) {
      for (uint8_t byte_mask : {0xFu, 0x5u}) {
        SCOPED_TRACE(::testing::Message() << "offset " << offset << " mask 0x" << std::hex << mask
                                          << " byte mask 0x" << +byte_mask);
        // A wave32 occupies half of each physical wave64 register.
        for (uint32_t lane = 0; lane < 64; ++lane) {
          fx.cu->write_vgpr(reg - 1, lane, seed(static_cast<int32_t>(lane) - 64));
          fx.cu->write_vgpr(reg, lane, seed(static_cast<int32_t>(lane)));
        }
        // A source that starts before the destination reads the preceding
        // register's last word, so the seeded registers must be adjacent.
        ASSERT_EQ(storage_of(reg - 1) + 64, storage_of(reg));
        auto writes = regs.write_vgpr_region(reg, 1, mask, byte_mask);
        writes.set_lanes(0, std::span<const uint32_t>(storage_of(reg) + offset, 32));
        const uint32_t bit_mask = byte_mask == 0xF ? 0xffffffffu : 0x00ff00ffu;
        for (uint32_t lane = 0; lane < 64; ++lane) {
          EXPECT_EQ(fx.cu->read_vgpr_storage(reg - 1, lane), seed(static_cast<int32_t>(lane) - 64));
          uint32_t expected = seed(static_cast<int32_t>(lane));
          if (lane < 32 && (mask & (uint64_t{1} << lane))) {
            expected =
                (expected & ~bit_mask) | (seed(static_cast<int32_t>(lane) + offset) & bit_mask);
          }
          EXPECT_EQ(fx.cu->read_vgpr_storage(reg, lane), expected);
        }
      }
    }
  }
}

TEST(RegisterAccessTest, WriteRegionSetLanesRespectsDeniedOwnership) {
  Fixture fx(rocjitsu::IsaFamily::Cdna4, kSgprsPerWave, 2);
  ASSERT_NE(fx.wf, nullptr);
  auto *other = fx.cu->dispatch_wf(1, 0, kSgprsPerWave, kVgprsPerWave);
  ASSERT_NE(other, nullptr);
  const uint32_t boundary = other->vgpr_alloc().base - 1;
  fx.cu->write_vgpr(boundary, 0, 0x1234u);
  fx.cu->write_vgpr(boundary + 1, 0, 0x5678u);
  auto denied = RegisterAccess(*fx.wf).write_vgpr_region(boundary, 2, ~uint64_t{0});
  ASSERT_FALSE(denied.valid());
  std::vector<uint32_t> values(fx.wf->wf_size(), 0xABCDEFu);
  denied.set_lanes(0, values);
  denied.set_lanes(1, values);
  EXPECT_EQ(fx.cu->read_vgpr_storage(boundary, 0), 0x1234u);
  EXPECT_EQ(fx.cu->read_vgpr_storage(boundary + 1, 0), 0x5678u);
  EXPECT_TRUE(fx.plugin->writes.empty());
}

TEST(RegisterAccessTest, ReadWriteRegionObservesThenAllowsWrites) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  uint32_t base = fx.vgpr_base();
  fx.cu->write_vgpr(base + 9, 3, 0x1234u);

  RegisterAccess regs(*fx.cu);
  auto region = regs.readwrite_vgpr_region(base + 9, /*reg_count=*/1, /*lane_mask=*/0x8);

  ASSERT_EQ(fx.plugin->reads.size(), 1u);
  EXPECT_EQ(fx.plugin->reads[0].physical_reg, base + 9);
  EXPECT_EQ(fx.plugin->reads[0].lane_mask, 0x8u);
  ASSERT_EQ(fx.plugin->writes.size(), 1u);
  EXPECT_EQ(fx.plugin->writes[0].physical_reg, base + 9);
  EXPECT_EQ(fx.plugin->writes[0].lane_mask, 0x8u);
  auto lanes = region.read_lanes(0);
  ASSERT_TRUE(lanes.succeeded());
  EXPECT_EQ(lanes.value()[3], 0x1234u);

  region.write().set_lane(/*relative_reg=*/0, /*lane=*/3, 0x5678u);
  EXPECT_EQ(lanes.value()[3], 0x5678u);
}

TEST(RegisterAccessTest, MaskedLaneWritePreservesBytesWithoutSyntheticRead) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  const uint32_t reg = fx.vgpr_base() + 11;
  fx.cu->write_vgpr(reg, 3, 0xAABBCCDDu);

  cdna4::Operand destination(32, cdna4::OperandType::OPR_VGPR, 11);
  RegisterAccess(*fx.wf).write_lane_masked(destination, /*lane=*/3, /*value=*/0x00003300u,
                                           /*byte_mask=*/0b0010);

  EXPECT_TRUE(fx.plugin->reads.empty());
  ASSERT_EQ(fx.plugin->writes.size(), 1u);
  EXPECT_EQ(fx.plugin->writes[0].physical_reg, reg);
  EXPECT_EQ(fx.plugin->writes[0].lane_mask, 1u << 3);
  EXPECT_EQ(fx.plugin->writes[0].byte_mask, 0b0010);
  EXPECT_EQ(fx.cu->read_vgpr_storage(reg, 3), 0xAABB33DDu);
}

TEST(RegisterAccessTest, PartialByteReadWriteRegionUsesDeclaredReadAndWriteMasks) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  uint32_t reg = fx.vgpr_base() + 10;
  fx.cu->write_vgpr(reg, 3, 0xAABBCCDDu);

  RegisterAccess regs(*fx.cu);
  auto symmetric =
      regs.readwrite_vgpr_region(reg, /*reg_count=*/1, /*lane_mask=*/1u << 3, /*byte_mask=*/0b0010);
  EXPECT_EQ(symmetric.read().lane(0, 3), 0x0000CC00u);
  symmetric.write().set_lane(0, 3, 0x11223344u);
  EXPECT_EQ(fx.cu->read_vgpr_storage(reg, 3), 0xAABB33DDu);
  ASSERT_EQ(fx.plugin->reads.size(), 1u);
  EXPECT_EQ(fx.plugin->reads[0].byte_mask, 0b0010);
  ASSERT_EQ(fx.plugin->writes.size(), 1u);
  EXPECT_EQ(fx.plugin->writes[0].byte_mask, 0b0010);

  fx.plugin->reads.clear();
  fx.plugin->writes.clear();
  fx.cu->write_vgpr(reg, 3, 0xAABBCCDDu);
  auto asymmetric = regs.readwrite_vgpr_region(reg, /*reg_count=*/1, /*lane_mask=*/1u << 3,
                                               /*read_byte_mask=*/0b0010,
                                               /*write_byte_mask=*/0b1100);
  EXPECT_EQ(asymmetric.read().lane(0, 3), 0x0000CC00u);
  asymmetric.write().set_lane(0, 3, 0x11223344u);
  EXPECT_EQ(fx.cu->read_vgpr_storage(reg, 3), 0x1122CCDDu);
  ASSERT_EQ(fx.plugin->reads.size(), 1u);
  EXPECT_EQ(fx.plugin->reads[0].byte_mask, 0b0010);
  ASSERT_EQ(fx.plugin->writes.size(), 1u);
  EXPECT_EQ(fx.plugin->writes[0].byte_mask, 0b1100);
}

TEST(RegisterAccessTest, Scalar64ReadObservesBothRegisters) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  uint32_t base = fx.vgpr_base();
  fx.cu->write_vgpr(base + 11, 6, 0x89ABCDEFu);
  fx.cu->write_vgpr(base + 12, 6, 0x01234567u);

  RegisterAccess regs(*fx.cu);
  EXPECT_EQ(regs.read_vgpr64(base + 11, 6), 0x0123456789ABCDEFull);

  ASSERT_EQ(fx.plugin->reads.size(), 2u);
  EXPECT_EQ(fx.plugin->reads[0].wavefront, fx.wf);
  EXPECT_EQ(fx.plugin->reads[0].physical_reg, base + 11);
  EXPECT_EQ(fx.plugin->reads[0].lane_mask, 1ULL << 6);
  EXPECT_EQ(fx.plugin->reads[1].wavefront, fx.wf);
  EXPECT_EQ(fx.plugin->reads[1].physical_reg, base + 12);
  EXPECT_EQ(fx.plugin->reads[1].lane_mask, 1ULL << 6);
}

TEST(RegisterAccessTest, Sgpr64ReadObservesBothRegisters) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  uint32_t base = fx.sgpr_base();
  fx.cu->write_sgpr(base + 17, 0x89ABCDEFu);
  fx.cu->write_sgpr(base + 18, 0x01234567u);

  RegisterAccess regs(*fx.wf);
  EXPECT_EQ(regs.read_sgpr64(base + 17), 0x0123456789ABCDEFull);

  ASSERT_EQ(fx.plugin->sgpr_reads.size(), 2u);
  EXPECT_EQ(fx.plugin->sgpr_reads[0], base + 17);
  EXPECT_EQ(fx.plugin->sgpr_reads[1], base + 18);
  EXPECT_EQ(fx.plugin->scalar_reads, (std::vector<RegisterRef>{{RegClass::SGPR, 17, 2}}));

  ASSERT_TRUE(regs.write_sgpr64(base + 19, 0xABCDEF0123456789ull).succeeded());
  ASSERT_EQ(fx.plugin->sgpr_writes.size(), 2u);
  EXPECT_EQ(fx.plugin->sgpr_writes[0], base + 19);
  EXPECT_EQ(fx.plugin->sgpr_writes[1], base + 20);
  EXPECT_EQ(fx.plugin->scalar_writes, (std::vector<RegisterRef>{{RegClass::SGPR, 19, 2}}));
  fx.plugin->sgpr_reads.clear();
  EXPECT_EQ(fx.cu->read_sgpr(base + 19), 0x23456789u);
  EXPECT_EQ(fx.cu->read_sgpr(base + 20), 0xABCDEF01u);
}

TEST(ScalarOperandSelectorsTest, Classifies64BitRegisterSources) {
  EXPECT_TRUE(is_src_scalar_register_pair(0));
  EXPECT_TRUE(is_src_scalar_register_pair(kVccSelectorFirst));
  EXPECT_TRUE(is_src_scalar_register_pair(kTtmpSelectorFirst));
  EXPECT_TRUE(is_src_scalar_register_pair(kExecSelectorFirst));
  EXPECT_TRUE(is_src_scalar_register_pair(kFlatScratchBaseSelectorFirst));

  EXPECT_FALSE(is_src_scalar_register_pair(kVccSelectorLast));
  EXPECT_FALSE(is_src_scalar_register_pair(kLegacyM0Selector));
  EXPECT_FALSE(is_src_scalar_register_pair(128));
  EXPECT_FALSE(is_src_scalar_register_pair(kFlatScratchBaseSelectorLast));
  EXPECT_FALSE(is_src_scalar_register_pair(242));
}

TEST(ScalarOperandSelectorsTest, SelectsM0AndNullLayoutByArchitecture) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    EXPECT_EQ(scalar_m0_selector(arch), kLegacyM0Selector);
    EXPECT_FALSE(scalar_selector_is_null(arch, kLegacyM0Selector));
    EXPECT_FALSE(scalar_selector_is_null(arch, kGfx10NullSelector));
  }

  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    EXPECT_EQ(scalar_m0_selector(arch), kLegacyM0Selector);
    EXPECT_TRUE(scalar_selector_is_null(arch, kGfx10NullSelector));
  }

  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                                   rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    EXPECT_EQ(scalar_m0_selector(arch), kModernM0Selector);
    EXPECT_TRUE(scalar_selector_is_null(arch, kModernNullSelector));
  }
}

TEST(ScalarOperandSelectorsTest, RejectsRangesThatCrossArchitecturalRegisterFiles) {
  Fixture fx(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_in_trap_handler(true); // Exercise the privileged TTMP storage and its range bounds.

  auto ttmps = resolve_scalar_register_range(*fx.wf, kTtmpSelectorFirst, kTtmpRegisterCount);
  ASSERT_TRUE(ttmps.has_value());
  EXPECT_EQ(ttmps->storage, ScalarRegisterStorage::TTMP);
  EXPECT_EQ(ttmps->index, 0u);
  EXPECT_EQ(ttmps->width, kTtmpRegisterCount);

  EXPECT_FALSE(resolve_scalar_register_range(*fx.wf, kTtmpSelectorLast, 2).has_value());
  EXPECT_FALSE(resolve_scalar_register_range(*fx.wf, kScalarSgprSelectorLast, 2).has_value());

  auto vcc = resolve_scalar_register_range(*fx.wf, kVccSelectorFirst, 2);
  ASSERT_TRUE(vcc.has_value());
  EXPECT_EQ(vcc->storage, ScalarRegisterStorage::VCC);
  EXPECT_EQ(vcc->index, 0u);
  EXPECT_EQ(vcc->width, 2u);
}

TEST(ScalarOperandSelectorsTest, ResolvesSpecialScalarStorageByArchitecture) {
  Fixture cdna4_fx(rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(cdna4_fx.wf, nullptr);
  cdna4_fx.wf->set_scratch_base(0x2222222211111111ull);
  cdna4_fx.wf->set_vcc_raw(0x4444444433333333ull);
  cdna4_fx.wf->set_m0(0x55555555u);

  EXPECT_EQ(read_scalar_selector64(*cdna4_fx.wf, kFlatScratchSelectorFirst), 0x2222222211111111ull);
  EXPECT_EQ(read_scalar_selector64(*cdna4_fx.wf, kVccSelectorFirst), 0x4444444433333333ull);
  EXPECT_EQ(read_scalar_selector(*cdna4_fx.wf, kLegacyM0Selector), 0x55555555u);

  Fixture rdna4_fx(rocjitsu::IsaFamily::Rdna4, kSgprsPerWave, 1, kVgprsPerWave, 32);
  ASSERT_NE(rdna4_fx.wf, nullptr);
  auto null_range =
      resolve_scalar_register_range(*rdna4_fx.wf, kModernNullSelector, kTtmpRegisterCount);
  ASSERT_TRUE(null_range.has_value());
  EXPECT_EQ(null_range->storage, ScalarRegisterStorage::DISCARD);
  EXPECT_EQ(read_scalar_register(*rdna4_fx.wf, *null_range, 15), 0u);
}

TEST(RegisterAccessTest, ScalarLaneTransfersRequireBothExecutionBackends) {
  Fixture fx(IsaFamily::Cdna5);
  ASSERT_NE(fx.wf, nullptr);
  fx.cu->set_plugin_group(nullptr);
  using Type = cdna5::OperandType;
  const cdna5::Operand src(32, Type::OPR_SRC_VGPR, 259);
  const cdna5::Operand dst(32, Type::OPR_SREG, 7);
  ScopedIsaExecutionBackend model(nullptr);
  cdna5::Operand model_src(32, Type::OPR_SRC_VGPR, 259);
  cdna5::Operand model_dst(32, Type::OPR_SREG, 7);
  static_cast<Operand &>(model_src) = src;
  static_cast<Operand &>(model_dst) = dst;
  ASSERT_FALSE(model_src.execution_backend_available());
  ASSERT_FALSE(model_dst.execution_backend_available());
  fx.cu->write_vgpr(fx.vgpr_base() + 3, 0, 13);
  fx.cu->write_sgpr(fx.sgpr_base() + 7, 42);
  fx.wf->set_exec(1);
  for (bool missing_source : {true, false}) {
    fx.wf->clear_instruction_execution_error();
    arith::execute_read_lane<true>(*fx.wf, fx.cu->arithmetic_flags(),
                                   missing_source ? dst : model_dst,
                                   missing_source ? model_src : src);
    EXPECT_EQ(fx.wf->instruction_execution_error(),
              InstructionExecutionError::MissingExecutionBackend);
    EXPECT_EQ(fx.cu->read_sgpr_storage(fx.sgpr_base() + 7), 42u);
  }
}

TEST(RegisterAccessTest, SelectedLanesKeepCustomOperandCallbacks) {
  Fixture fx(IsaFamily::Cdna5);
  ASSERT_NE(fx.wf, nullptr);
  class Source final : public Operand {
  public:
    explicit Source(Fixture &fixture) : Operand(32, 3), fixture_(fixture) {
      is_vgpr_ = true;
      initialize_vgpr_reference(3);
    }
    bool execution_backend_available() const override { return true; }
    uint32_t read_lane(const Wavefront &wf, uint32_t lane) const override {
      fixture_.cu->set_plugin_group(fixture_.plugin_group);
      return RegisterAccess(wf).read_vgpr(wf.vgpr_alloc().base + 3, lane);
    }

  private:
    Fixture &fixture_;
  } source(fx);
  ASSERT_EQ(source.decoded_whole_vgpr(), 3u);
  cdna5::Operand dst(32, cdna5::OperandType::OPR_SREG, 7);
  fx.cu->write_vgpr(fx.vgpr_base() + 3, 31, 42);
  fx.wf->set_exec(1u << 31);
  const auto flags = fx.cu->arithmetic_flags();
  for (bool first : {false, true}) {
    fx.cu->set_plugin_group(nullptr);
    fx.plugin->reads.clear();
    fx.plugin->sgpr_writes.clear();
    if (first) {
      arith::execute_read_lane<true>(*fx.wf, flags, dst, static_cast<const Operand &>(source));
    } else {
      arith::execute_read_lane<false>(*fx.wf, flags, dst, source, 31);
    }
    EXPECT_FALSE(fx.wf->instruction_execution_failed());
    EXPECT_EQ(fx.cu->read_sgpr_storage(fx.sgpr_base() + 7), 42u);
    ASSERT_EQ(fx.plugin->reads.size(), 1u);
    EXPECT_EQ(fx.plugin->reads.front().lane_mask, 1u << 31);
    ASSERT_EQ(fx.plugin->sgpr_writes.size(), 1u);
    EXPECT_EQ(fx.plugin->sgpr_writes.front(), fx.sgpr_base() + 7);
  }
}

TEST(RegisterAccessTest, ScalarLaneTransfersUseTheLiveBankAndObserveOnlyTheSelectedLane) {
  Fixture fx(IsaFamily::Cdna5, kSgprsPerWave, 1, 512, 32, 272);
  ASSERT_NE(fx.wf, nullptr);
  using Type = cdna5::OperandType;
  cdna5::Operand dst(32, Type::OPR_SREG, 7);
  cdna5::Operand src(32, Type::OPR_SRC_VGPR, 257);
  cdna5::Operand delegated(32, Type::OPR_SRC_VGPR, 258);
  src.set_vgpr_msb_role(VgprMsbRole::Src0);
  const auto base = fx.vgpr_base();
  fx.cu->write_vgpr(base + 1, 3, 11);
  fx.cu->write_vgpr(base + 2, 3, 12);
  fx.cu->write_vgpr(base + 257, 0, 13);
  fx.cu->write_vgpr(base + 257, 3, 14);
  fx.cu->write_vgpr(base + 257, 31, 15);
  const auto flags = fx.cu->arithmetic_flags();
  auto result = [&] { return fx.cu->read_sgpr_storage(fx.sgpr_base() + 7); };

  for (bool observed : {false, true}) {
    fx.cu->set_plugin_group(observed ? fx.plugin_group : nullptr);
    fx.plugin->reads.clear();
    fx.plugin->sgpr_writes.clear();
    fx.wf->set_exec(0x18);
    fx.wf->set_vgpr_msb_mode(0);
    arith::execute_read_lane<true>(*fx.wf, flags, dst, src);
    EXPECT_EQ(result(), 11u);
    fx.wf->set_vgpr_msb_mode(1);
    arith::execute_read_lane<true>(*fx.wf, flags, dst, src);
    EXPECT_EQ(result(), 14u);
    {
      ScopedOperandDelegate redirect(src, &delegated);
      arith::execute_read_lane<true>(*fx.wf, flags, dst, src);
      EXPECT_EQ(result(), 12u);
    }
    fx.wf->set_exec(0);
    arith::execute_read_lane<true>(*fx.wf, flags, dst, src);
    EXPECT_EQ(result(), 13u);
    arith::execute_read_lane<false>(*fx.wf, flags, dst, src, 63);
    EXPECT_EQ(result(), 15u);
    ASSERT_FALSE(fx.wf->instruction_execution_failed());
    ASSERT_EQ(fx.plugin->reads.size(), observed ? 5u : 0u);
    EXPECT_EQ(fx.plugin->sgpr_writes.size(), observed ? 5u : 0u);
    if (observed) {
      EXPECT_EQ(fx.plugin->reads[1].physical_reg, base + 257);
      EXPECT_EQ(fx.plugin->reads[1].lane_mask, 8u);
      EXPECT_EQ(fx.plugin->reads[3].lane_mask, 1u);
      EXPECT_EQ(fx.plugin->reads[4].lane_mask, 1ull << 31);
    }
  }
}

TEST(RegisterAccessTest, ScalarLaneTransfersKeepRoundedBoundsAndNamedDestinations) {
  Fixture fx(IsaFamily::Cdna4, 17);
  ASSERT_NE(fx.wf, nullptr);
  fx.cu->set_plugin_group(nullptr);
  using Type = cdna4::OperandType;
  cdna4::Operand src(32, Type::OPR_SRC_VGPR, 256);
  fx.cu->write_vgpr(fx.vgpr_base(), 63, 42);
  fx.cu->write_sgpr(fx.sgpr_base() + 32, 17);
  fx.wf->set_exec(uint64_t{1} << 63);
  auto read = [&](uint32_t selector) {
    cdna4::Operand dst(32, Type::OPR_SREG, selector);
    arith::execute_read_lane<true>(*fx.wf, fx.cu->arithmetic_flags(), dst, src);
  };
  read(31);
  read(32);
  EXPECT_EQ(fx.cu->read_sgpr_storage(fx.sgpr_base() + 31), 42u);
  EXPECT_EQ(fx.cu->read_sgpr_storage(fx.sgpr_base() + 32), 17u);
  fx.wf->set_vcc_raw(0x1234567800000000ull);
  read(kVccSelectorFirst);
  EXPECT_EQ(fx.wf->vcc(), 0x123456780000002aull);
}

TEST(RegisterAccessTest, ScalarSelectedLaneReadRejectsAnotherWaveBlock) {
  constexpr uint32_t kSmallVgprBlock = 16;
  Fixture fx(rocjitsu::IsaFamily::Rdna4, kSgprsPerWave, /*wavefront_slots=*/2, kSmallVgprBlock,
             /*wave_size=*/32);
  ASSERT_NE(fx.wf, nullptr);
  auto *adjacent_wave =
      fx.cu->dispatch_wf(/*wg_id=*/1, /*pc=*/0, kSgprsPerWave, kSmallVgprBlock, 32);
  ASSERT_NE(adjacent_wave, nullptr);
  ASSERT_EQ(adjacent_wave->vgpr_alloc().base, fx.vgpr_base() + kSmallVgprBlock);

  constexpr uint32_t kSentinel = 0x12345678u;
  fx.cu->write_vgpr(adjacent_wave->vgpr_alloc().base, 3, kSentinel);
  rdna4::Operand adjacent_vgpr(32, rdna4::OperandType::OPR_VGPR, kSmallVgprBlock);

  EXPECT_EQ(RegisterAccess(*fx.wf).read_scalar_selected_lane(adjacent_vgpr, 3), 0u);
  EXPECT_TRUE(fx.plugin->reads.empty());
  EXPECT_EQ(fx.cu->read_vgpr_storage(adjacent_wave->vgpr_alloc().base, 3), kSentinel);
}

TEST(RegisterAccessTest, LanePair32PreservesRegisterPairsAndSplatsSingleWords) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  RegisterAccess regs(*fx.wf);

  const uint32_t sgpr_base = fx.sgpr_base();
  fx.cu->write_sgpr(sgpr_base + 8, 0x11111111u);
  fx.cu->write_sgpr(sgpr_base + 9, 0x22222222u);
  cdna4::Operand sgpr_pair(64, cdna4::OperandType::OPR_SRC_SIMPLE, 8);
  OperandPair32 pair = regs.read_lane_pair32(sgpr_pair, 0);
  EXPECT_EQ(pair.lo, 0x11111111u);
  EXPECT_EQ(pair.hi, 0x22222222u);

  fx.wf->set_vcc_raw(0x4444444433333333ull);
  cdna4::Operand vcc_pair(64, cdna4::OperandType::OPR_SRC_SIMPLE, 106);
  pair = regs.read_lane_pair32(vcc_pair, 0);
  EXPECT_EQ(pair.lo, 0x33333333u);
  EXPECT_EQ(pair.hi, 0x44444444u);

  fx.wf->set_in_trap_handler(true);
  fx.wf->set_ttmp(0, 0x55555555u);
  fx.wf->set_ttmp(1, 0x66666666u);
  cdna4::Operand ttmp_pair(64, cdna4::OperandType::OPR_SRC_SIMPLE, 108);
  pair = regs.read_lane_pair32(ttmp_pair, 0);
  EXPECT_EQ(pair.lo, 0x55555555u);
  EXPECT_EQ(pair.hi, 0x66666666u);

  cdna4::Operand inline_one(64, cdna4::OperandType::OPR_SRC_SIMPLE, 242);
  pair = regs.read_lane_pair32(inline_one, 0);
  EXPECT_EQ(pair.lo, 0x3F800000u);
  EXPECT_EQ(pair.hi, 0x3F800000u);

  fx.wf->set_m0(0x77777777u);
  cdna4::Operand m0(64, cdna4::OperandType::OPR_SRC_SIMPLE, 124);
  pair = regs.read_lane_pair32(m0, 0);
  EXPECT_EQ(pair.lo, 0x77777777u);
  EXPECT_EQ(pair.hi, 0x77777777u);

  cdna4::Operand literal64(64, cdna4::OperandType::OPR_SRC_SIMPLE, 0x9999999988888888ull, true);
  pair = regs.read_lane_pair32(literal64, 0);
  EXPECT_EQ(pair.lo, 0x88888888u);
  EXPECT_EQ(pair.hi, 0x99999999u);
}

TEST(RegisterAccessTest, LanePair32ReadsGfx1250FlatScratchBase) {
  Fixture fx(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(fx.wf, nullptr);

  // SRC_FLAT_SCRATCH_BASE reads { PRIVATE_BASE[63:58], 1'0, 5'0, SCRATCH_BASE[56:7], 2'0 }.
  constexpr uint64_t kScratchBase = 0x7fefe9130000ull;
  constexpr uint64_t kPrivateBase = 0x1000000000000000ull;
  fx.wf->set_scratch_base(kScratchBase);
  fx.wf->set_apertures(0, 0, kPrivateBase, kPrivateBase + 0xffff, /*override_launch=*/true);
  // Either selector supplies the whole base to a 64-bit source.
  for (const auto selector : {cdna5::OpSelSrc::OPR_SRC_SRC_FLAT_SCRATCH_BASE_LO,
                              cdna5::OpSelSrc::OPR_SRC_SRC_FLAT_SCRATCH_BASE_HI}) {
    SCOPED_TRACE(static_cast<int>(selector));
    cdna5::Operand flat_scratch_base(64, cdna5::OperandType::OPR_SRC, static_cast<int>(selector));
    const OperandPair32 pair = RegisterAccess(*fx.wf).read_lane_pair32(flat_scratch_base, 0);
    EXPECT_EQ(pair.lo, 0x7f489800u);
    EXPECT_EQ(pair.hi, 0x100003ffu);
  }
}

TEST(RegisterAccessTest, ReplicatedScalarPairObservesOnlyOneScalarWord) {
  Fixture fx(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(fx.wf, nullptr);
  RegisterAccess regs(*fx.wf);
  fx.cu->write_sgpr(fx.sgpr_base() + 8, 0x11223344u);
  fx.cu->write_sgpr(fx.sgpr_base() + 9, 0x55667788u);
  cdna5::Operand source(64, cdna5::OperandType::OPR_SRC, 8);

  const auto scalar = regs.read_lane_pair32(source, 0, ScalarPairMode::Replicate32);
  EXPECT_EQ(scalar.lo, 0x11223344u);
  EXPECT_EQ(scalar.hi, 0x11223344u);
  ASSERT_EQ(fx.plugin->sgpr_reads.size(), 1u);
  EXPECT_EQ(fx.plugin->sgpr_reads[0], fx.sgpr_base() + 8);
}

TEST(RegisterAccessTest, CuBoundSgprWritesCannotBypassObservation) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  const uint32_t reg = fx.sgpr_base() + 7;
  fx.cu->write_sgpr(reg, 0x11112222u);

  RegisterAccess registers(*fx.cu);
  fx.wf->clear_instruction_execution_error();
  EXPECT_TRUE(registers.write_sgpr(reg, 0x33334444u).failed());
  EXPECT_EQ(fx.wf->instruction_execution_error(), InstructionExecutionError::InvalidRegisterAccess);
  fx.wf->clear_instruction_execution_error();
  EXPECT_TRUE(registers.write_sgpr64(reg, 0x5555666677778888ull).failed());
  EXPECT_EQ(fx.wf->instruction_execution_error(), InstructionExecutionError::InvalidRegisterAccess);

  EXPECT_EQ(fx.cu->read_sgpr_storage(reg), 0x11112222u);
  EXPECT_TRUE(fx.plugin->sgpr_writes.empty());
}

TEST(RegisterAccessTest, Sgpr64AccessDoesNotCrossPhysicalBlockBoundary) {
  Fixture fx(rocjitsu::IsaFamily::Cdna4, kSgprsPerWave, /*wavefront_slots=*/2);
  ASSERT_NE(fx.wf, nullptr);
  auto *adjacent_wave = fx.cu->dispatch_wf(/*wg_id=*/1, /*pc=*/0, kSgprsPerWave, kVgprsPerWave);
  ASSERT_NE(adjacent_wave, nullptr);
  ASSERT_EQ(adjacent_wave->sgpr_alloc().base, fx.sgpr_base() + fx.cu->sgpr_allocation_block_size());

  const uint32_t boundary = adjacent_wave->sgpr_alloc().base - 1;
  constexpr uint32_t kLowSentinel = 0xA5A5A5A5u;
  constexpr uint32_t kAdjacentSentinel = 0x11112222u;
  fx.cu->write_sgpr(boundary, kLowSentinel);
  fx.cu->write_sgpr(adjacent_wave->sgpr_alloc().base, kAdjacentSentinel);

  RegisterAccess registers(*fx.wf);
  EXPECT_TRUE(registers.write_sgpr64(boundary, 0x3333444455556666ull).succeeded());
  EXPECT_FALSE(fx.wf->instruction_execution_failed());

  EXPECT_EQ(fx.cu->read_sgpr_storage(boundary), kLowSentinel);
  EXPECT_EQ(fx.cu->read_sgpr_storage(adjacent_wave->sgpr_alloc().base), kAdjacentSentinel);
  EXPECT_TRUE(fx.plugin->sgpr_writes.empty());

  EXPECT_EQ(registers.read_sgpr64(boundary), 0u);
  EXPECT_TRUE(fx.plugin->sgpr_reads.empty());
}

TEST(RegisterAccessTest, SgprReadRegionRejectsWholeRangeBeforeCallbacks) {
  Fixture fx(rocjitsu::IsaFamily::Cdna4, kSgprsPerWave, /*wavefront_slots=*/2);
  ASSERT_NE(fx.wf, nullptr);
  auto *adjacent_wave = fx.cu->dispatch_wf(/*wg_id=*/1, /*pc=*/0, kSgprsPerWave, kVgprsPerWave);
  ASSERT_NE(adjacent_wave, nullptr);

  const uint32_t first = adjacent_wave->sgpr_alloc().base - 2;
  fx.cu->write_sgpr(first, 0x11223344u);
  fx.cu->write_sgpr(first + 1, 0x55667788u);
  fx.cu->write_sgpr(adjacent_wave->sgpr_alloc().base, 0xA5A5A5A5u);
  fx.cu->write_sgpr(adjacent_wave->sgpr_alloc().base + 1, 0x5A5A5A5Au);

  RegisterAccess registers(*fx.wf);
  auto denied = registers.read_sgpr_region(first, 4);
  EXPECT_FALSE(denied.valid());
  EXPECT_EQ(denied.qword(0), 0u);
  EXPECT_TRUE(fx.plugin->sgpr_reads.empty());

  auto owned = registers.read_sgpr_region(first, 2);
  ASSERT_TRUE(owned.valid());
  EXPECT_EQ(owned.qword(), 0x5566778811223344ull);
  ASSERT_EQ(fx.plugin->sgpr_reads.size(), 2u);
  EXPECT_EQ(fx.plugin->sgpr_reads[0], first);
  EXPECT_EQ(fx.plugin->sgpr_reads[1], first + 1);
  EXPECT_EQ(fx.plugin->sgpr_read_wavefronts[0], fx.wf);
  EXPECT_EQ(fx.plugin->sgpr_read_wavefronts[1], fx.wf);
  EXPECT_EQ(fx.plugin->scalar_reads,
            (std::vector<RegisterRef>{{RegClass::SGPR, kSgprsPerWave - 2, 2}}));
}

TEST(RegisterAccessTest, Scalar64OperandAndExplicitMaskWritesAreAtomic) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  constexpr int kLastSgprSelector = static_cast<int>(kSgprsPerWave - 1);
  const uint32_t last_sgpr = fx.sgpr_base() + kSgprsPerWave - 1;
  constexpr uint32_t kSentinel = 0xA5A5A5A5u;
  fx.cu->write_sgpr(last_sgpr, kSentinel);

  resolve_dst_write64(*fx.wf, kLastSgprSelector, 0x1122334455667788ull);

  EXPECT_EQ(fx.cu->read_sgpr_storage(last_sgpr), kSentinel);
  EXPECT_TRUE(fx.plugin->sgpr_writes.empty());
  EXPECT_EQ(resolve_src_scalar64(*fx.wf, kLastSgprSelector, /*m0_ev=*/124), 0u);
  EXPECT_TRUE(fx.plugin->sgpr_reads.empty());

  write_explicit_lane_mask(last_sgpr, *fx.wf, 0xFFEEDDCCBBAA9988ull);
  EXPECT_EQ(fx.cu->read_sgpr_storage(last_sgpr), kSentinel);
  EXPECT_TRUE(fx.plugin->sgpr_writes.empty());
}

TEST(RegisterAccessTest, Gfx10NullDiscardsCarryDestinations) {
  // CLR's gfx1030 pitched-copy kernel uses V_MAD_U64_U32 with SDST=NULL.
  for (const auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    Fixture fx(arch);
    ASSERT_NE(fx.wf, nullptr);
    fx.wf->set_exec_raw(0x123456789abcdef0ull);
    fx.wf->set_vcc_raw(0x13579bdf2468ace0ull);
    EXPECT_EQ(resolve_src_scalar(*fx.wf, kGfx10NullSelector, 124), 0u);
    EXPECT_EQ(resolve_src_scalar64(*fx.wf, kGfx10NullSelector, 124), 0u);
    resolve_dst_write(*fx.wf, kGfx10NullSelector, ~uint32_t{0}, 124);
    resolve_dst_write64(*fx.wf, kGfx10NullSelector, ~uint64_t{0});
    EXPECT_EQ(fx.wf->instruction_execution_error(), InstructionExecutionError::None);
    EXPECT_EQ(fx.wf->exec_raw(), 0x123456789abcdef0ull);
    EXPECT_EQ(fx.wf->vcc(), 0x13579bdf2468ace0ull);
    EXPECT_TRUE(fx.plugin->sgpr_writes.empty());
  }
}

TEST(RegisterAccessTest, Gfx10TtmpWritesCheckPrivilegeAtIssue) {
  Fixture fx(rocjitsu::IsaFamily::Rdna2);
  ASSERT_NE(fx.wf, nullptr);
  constexpr auto selector = kTtmpSelectorFirst;
  fx.wf->set_ttmp(0, 0x12345678);
  const auto ignored = resolve_scalar_destination_range(*fx.wf, selector, 2);
  ASSERT_TRUE(ignored);
  EXPECT_EQ(ignored->storage, ScalarRegisterStorage::DISCARD);
  resolve_dst_write(*fx.wf, selector, 0, 124);
  EXPECT_TRUE(fx.plugin->scalar_writes.empty());
  EXPECT_EQ(fx.wf->ttmp(0), 0x12345678u);

  fx.wf->set_in_trap_handler(true);
  RegisterAccess(*fx.wf).write_scalar_unobserved(*ignored, 0, 0);
  EXPECT_EQ(fx.wf->ttmp(0), 0x12345678u);
  const auto allowed = resolve_scalar_destination_range(*fx.wf, selector, 2);
  ASSERT_TRUE(allowed);
  EXPECT_EQ(allowed->storage, ScalarRegisterStorage::TTMP);
  resolve_dst_write64(*fx.wf, selector, 0x56780000abcduLL);
  EXPECT_EQ(fx.wf->ttmp(0), 0xabcdu);
  EXPECT_EQ(fx.wf->ttmp(1), 0x5678u);
  fx.wf->set_in_trap_handler(false);
  RegisterAccess(*fx.wf).write_scalar_unobserved(*allowed, 1, 0u);
  EXPECT_EQ(fx.wf->ttmp(1), 0u);
}

TEST(RegisterAccessTest, TrapSelectorsUseDedicatedWaveStorage) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);

  constexpr int kTtmp0 = 108;
  fx.wf->set_in_trap_handler(true);
  fx.wf->set_ttmp(0, 0x11223344u);
  fx.wf->set_ttmp(1, 0x55667788u);

  EXPECT_EQ(resolve_src_scalar(*fx.wf, kTtmp0, /*m0_ev=*/124), 0x11223344u);
  EXPECT_EQ(resolve_src_scalar64(*fx.wf, kTtmp0, /*m0_ev=*/124), 0x5566778811223344ull);

  resolve_dst_write(*fx.wf, kTtmp0, 0xAABBCCDDu, /*m0_ev=*/124);
  EXPECT_EQ(fx.wf->ttmp(0), 0xAABBCCDDu);
  resolve_dst_write64(*fx.wf, kTtmp0, 0x0123456789ABCDEFull);
  EXPECT_EQ(fx.wf->ttmp(0), 0x89ABCDEFu);
  EXPECT_EQ(fx.wf->ttmp(1), 0x01234567u);

  EXPECT_TRUE(fx.plugin->sgpr_reads.empty());
  EXPECT_TRUE(fx.plugin->sgpr_writes.empty());
  EXPECT_EQ(fx.plugin->scalar_reads,
            (std::vector<RegisterRef>{{RegClass::TTMP, 0, 1}, {RegClass::TTMP, 0, 2}}));
  EXPECT_EQ(fx.plugin->scalar_writes,
            (std::vector<RegisterRef>{{RegClass::TTMP, 0, 1}, {RegClass::TTMP, 0, 2}}));
  EXPECT_TRUE(std::ranges::all_of(fx.plugin->scalar_read_wavefronts,
                                  [&](const Wavefront *wf) { return wf == fx.wf; }));
  EXPECT_TRUE(std::ranges::all_of(fx.plugin->scalar_write_wavefronts,
                                  [&](const Wavefront *wf) { return wf == fx.wf; }));
}

TEST(RegisterAccessTest, IssuedScalarReturningAtomicChecksTtmpWritePermission) {
  class ChangePrivilege final : public ExecutionPlugin {
  public:
    ChangePrivilege() : ExecutionPlugin("change_privilege") {}
    void onAmdgpuAfterExecuteInstruction(uint64_t, const Instruction &, Wavefront &wave) override {
      wave.set_in_trap_handler(!wave.in_trap_handler());
    }
  };

  for (bool privileged : {false, true}) {
    SCOPED_TRACE(privileged);
    Fixture fx(rocjitsu::IsaFamily::Cdna2);
    ASSERT_NE(fx.wf, nullptr);
    ASSERT_TRUE(fx.plugin_group->add(std::make_unique<ChangePrivilege>()));
    fx.cu->set_plugin_group(fx.plugin_group);
    fx.l2.set_backing_memory(&fx.gpu_mem);
    constexpr uint64_t code = 0x1000, data = 0x4000;
    fx.wf->pc = code;
    fx.wf->set_in_trap_handler(privileged);
    fx.wf->set_ttmp(4, 5);
    fx.wf->debug_write_sgpr(0, data);
    fx.wf->debug_write_sgpr(1, 0);
    fx.gpu_mem.write32(data, 12);
    const auto words =
        cdna2::build_smem(cdna2::kSAtomicAddSmem, {.sbase = 0, .sdata = 112, .glc = 1, .imm = 1});
    fx.gpu_mem.write32(code, words[0]);
    fx.gpu_mem.write32(code + 4, words[1]);
    fx.gpu_mem.write32(code + 8, 0xbe860070u); // s_mov_b32 s6, ttmp4
    ASSERT_TRUE(fx.cu->step());
    EXPECT_EQ(fx.wf->in_trap_handler(), !privileged);
    EXPECT_EQ(fx.gpu_mem.read32(data), 17u);
    EXPECT_EQ(fx.wf->ttmp(4), privileged ? 12u : 5u);
    EXPECT_EQ(fx.wf->ensure_memory_wait_scoreboard().outstanding(WaitCounterKind::Ds), 1u);
    ASSERT_TRUE(fx.cu->step());
    EXPECT_EQ(fx.wf->debug_read_sgpr(6), privileged ? 12u : 5u);
    EXPECT_EQ(fx.cu->memory_wait_diagnostic_count(), unsigned(privileged));
  }
}

TEST(RegisterAccessTest, ScalarLoadWaitsFollowTtmpWritePrivilege) {
  constexpr uint64_t code = 0x1000, data = 0x4000;
  constexpr uint32_t load = 0xf4001c00, offset = 0xfa000000; // s_load_dword ttmp4, s[0:1], 0
  constexpr uint32_t read = 0xbe850370;                      // s_mov_b32 s5, ttmp4
  constexpr uint32_t read_indexed = 0xbe852e6f;              // s_movrels_b32 s5, ttmp3 with M0=1
  auto check = [&](bool load_privileged, bool consumer_privileged,
                   std::initializer_list<uint32_t> consumer, uint32_t result, unsigned warnings) {
    SCOPED_TRACE(testing::Message()
                 << "consumer opcode " << *consumer.begin() << ", load privileged "
                 << load_privileged << ", consumer privileged " << consumer_privileged);
    Fixture fx(rocjitsu::IsaFamily::Rdna2, kSgprsPerWave, 1, 16, 64);
    ASSERT_NE(fx.wf, nullptr);
    fx.l2.set_backing_memory(&fx.gpu_mem);
    fx.wf->pc = code;
    fx.wf->set_exec(1);
    fx.wf->set_in_trap_handler(load_privileged);
    fx.wf->set_ttmp(4, 5);
    fx.wf->set_m0(1);
    fx.wf->debug_write_sgpr(7, 17);
    fx.cu->write_vgpr(fx.vgpr_base(), 0, 77);
    fx.wf->debug_write_sgpr(0, data);
    fx.wf->debug_write_sgpr(1, 0);
    fx.wf->debug_write_sgpr(2, code + 12);
    fx.wf->debug_write_sgpr(3, 0);
    fx.gpu_mem.write32(data, 12);
    fx.gpu_mem.write32(data + 4, 22);
    fx.gpu_mem.write32(code, load);
    fx.gpu_mem.write32(code + 4, offset);
    // Return to the consumer with S_RFE_B64 s[2:3], or keep privilege with S_NOP.
    fx.gpu_mem.write32(code + 8, load_privileged && !consumer_privileged ? 0xbe802202 : 0xbf800000);
    uint64_t pc = code + 12;
    for (uint32_t word : consumer) {
      fx.gpu_mem.write32(pc, word);
      pc += 4;
    }
    fx.gpu_mem.write32(pc, read);
    ASSERT_TRUE(fx.cu->step());
    ASSERT_EQ(fx.wf->ensure_memory_wait_scoreboard().outstanding(WaitCounterKind::Ds), 1u);
    ASSERT_TRUE(fx.cu->step());
    ASSERT_EQ(fx.wf->pc, code + 12);
    ASSERT_EQ(fx.wf->in_trap_handler(), consumer_privileged);
    ASSERT_TRUE(fx.cu->step());
    EXPECT_EQ(fx.wf->pc, pc);
    EXPECT_EQ(fx.wf->ttmp(4), result);
    EXPECT_EQ(fx.cu->memory_wait_diagnostic_count(), warnings);
    if (load_privileged && !consumer_privileged && *consumer.begin() != read &&
        *consumer.begin() != read_indexed) {
      ASSERT_TRUE(fx.cu->step());
      EXPECT_EQ(fx.cu->memory_wait_diagnostic_count(), warnings + 1);
    }
    if (*consumer.begin() == read || *consumer.begin() == read_indexed) {
      EXPECT_EQ(fx.wf->debug_read_sgpr(5), result);
    }
  };

  for (bool privileged : {false, true}) {
    check(privileged, false, {read}, privileged ? 12 : 5, unsigned(privileged));
    check(true, privileged, {load, offset + 4}, privileged ? 22 : 12, unsigned(privileged));
    // s_mov_b32 ttmp4, 17 and v_readfirstlane_b32 ttmp4, v0
    check(true, privileged, {0xbef00391}, privileged ? 17 : 12, unsigned(privileged));
    check(true, privileged, {0x7ee00500}, privileged ? 77 : 12, unsigned(privileged));
    // M0 selects TTMP4 in s_movreld_b32 ttmp3, s7 and s_movrels_b32 s5, ttmp3.
    check(true, privileged, {0xbeef3007}, privileged ? 17 : 12, unsigned(privileged));
    check(true, privileged, {read_indexed}, 12, 1);
    // v_cmp_eq_u32_e64 ttmp[4:5], v0, v0 writes the active lane mask.
    check(true, privileged, {0xd4c20070, 0x02020100}, privileged ? 1 : 12, unsigned(privileged));
  }
}

TEST(RegisterAccessTest, CdnaMemoryRequiresTheWholeReturningDestination) {
  constexpr uint64_t code = 0x1000;
  constexpr uint64_t data = 0x4000;
  constexpr uint32_t sentinel = 0xcafecafe;
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    for (bool acc : {false, true}) {
      SCOPED_TRACE(acc);
      for (bool atomic : {false, true}) {
        for (bool in_range : {false, true}) {
          SCOPED_TRACE(testing::Message() << "atomic " << atomic << " in range " << in_range);
          Fixture fx(arch, 16, 1, 32, 64, 16);
          ASSERT_NE(fx.wf, nullptr);
          fx.wf->set_accum_offset(8);
          fx.l2.set_backing_memory(&fx.gpu_mem);
          fx.wf->pc = code;
          fx.wf->set_exec(1);
          fx.wf->debug_write_sgpr(4, data);
          fx.wf->debug_write_sgpr(5, 0);
          fx.cu->write_vgpr(fx.vgpr_base(), 0, 0);
          fx.cu->write_vgpr(fx.vgpr_base() + (acc ? amdgpu::ACC_VGPR_OFFSET : 0) + 1, 0, 1);
          for (uint32_t i = 0; i < 4; ++i) {
            fx.gpu_mem.write32(data + 4 * i, 5 + i);
          }
          const uint32_t dst = atomic ? (in_range ? 7 : 8) : (in_range ? 4 : 6);
          const uint32_t words = atomic ? 1 : 4;
          const uint32_t result = dst + (acc ? amdgpu::ACC_VGPR_OFFSET : 0);
          for (uint32_t i = 0; i < words; ++i) {
            fx.cu->write_vgpr(fx.vgpr_base() + result + i, 0, sentinel);
          }
          // global_load_dwordx4 or global_atomic_add (glc), followed by s_waitcnt vmcnt(0).
          fx.gpu_mem.write32(code, atomic ? 0xdd098000 : 0xdc5c8000);
          fx.gpu_mem.write32(code + 4,
                             (dst << 24) | (uint32_t(acc) << 23) | (atomic ? 0x40100 : 0x40000));
          fx.gpu_mem.write32(code + 8, 0xbf8c0f70);
          ASSERT_TRUE(fx.cu->step());
          ASSERT_TRUE(fx.cu->step());
          for (uint32_t i = 0; i < words; ++i) {
            EXPECT_EQ(fx.cu->read_vgpr_storage(fx.vgpr_base() + result + i, 0),
                      in_range ? 5 + i : sentinel);
          }
          fx.cu->l1_vector().flush_all();
          fx.l2.flush_all();
          EXPECT_EQ(fx.gpu_mem.read32(data), atomic && in_range ? 6u : 5u);
        }
      }
    }
  }
}

TEST(RegisterAccessTest, VgprBanksFollowTheAccumulatorSplit) {
  Fixture fx(IsaFamily::Cdna4, kSgprsPerWave, 1, 512, 64, 320);
  ASSERT_NE(fx.wf, nullptr);
  auto check = [&](uint32_t ordinary, uint32_t accum) {
    EXPECT_EQ(fx.wf->num_vgprs(), 320u);
    EXPECT_EQ(fx.wf->vgpr_bank(false).count, ordinary);
    EXPECT_EQ(fx.wf->vgpr_bank(true).count, accum);
  };
  check(256, 256);
  fx.wf->set_accum_offset(32);
  check(32, 256);
  fx.wf->set_accum_vgpr_base(192);
  check(192, 128);
  fx.wf->set_accum_vgpr_base(300);
  check(256, 20);
  fx.wf->set_accum_vgpr_base(400);
  check(256, 0);
  fx.wf->set_accum_vgpr_base(0);
  check(256, 256);
}

TEST(RegisterAccessTest, PlainBulkOperandsRequireTheIssuingCuAndAllocation) {
  Fixture local(IsaFamily::Cdna5, kSgprsPerWave, 1, 64, 32, 16);
  Fixture other(IsaFamily::Cdna5, kSgprsPerWave, 1, 64, 32, 16);
  ASSERT_NE(local.wf, nullptr);
  ASSERT_NE(other.wf, nullptr);
  local.cu->set_plugin_group(nullptr);
  other.cu->set_plugin_group(nullptr);
  RegisterAccess registers(*local.wf);
  cdna5::Operand last(32, cdna5::OperandType::OPR_VGPR, 15);
  cdna5::Operand outside(32, cdna5::OperandType::OPR_VGPR, 16);
  ASSERT_NE(registers.try_read_ordinary_vgpr(last), nullptr);
  EXPECT_EQ(registers.try_read_ordinary_vgpr(outside), nullptr);
  auto write = [](uint32_t *const *, uint64_t) {
    ADD_FAILURE() << "Unexpected bulk write";
    return 0;
  };
  EXPECT_FALSE(registers.try_masked_bulk_write_vgprs<2>(
      local.vgpr_base() + local.cu->vgpr_allocation_block_size() - 1, 1, write));
  InstructionComputeUnitView foreign(*other.cu, *local.wf);
  RegisterAccess wrong_cu(foreign);
  EXPECT_EQ(wrong_cu.try_read_ordinary_vgpr(last), nullptr);
  EXPECT_FALSE(wrong_cu.try_bulk_write_operand(last, 1, write));

  local.cu->free_wavefront_resources(*local.wf);
  EXPECT_EQ(registers.try_read_ordinary_vgpr(last), nullptr);
  EXPECT_FALSE(registers.try_bulk_write_operand(last, 1, write));
  ASSERT_EQ(local.cu->dispatch_wf(0, 0, kSgprsPerWave, 8, 32), local.wf);
  EXPECT_EQ(registers.try_read_ordinary_vgpr(last), nullptr);
}

TEST(RegisterAccessTest, OrdinaryPairRequiresTheCompleteLiveRange) {
  Fixture fx(IsaFamily::Cdna5, kSgprsPerWave, 1, 512, 32, 272);
  ASSERT_NE(fx.wf, nullptr);
  RegisterAccess registers(*fx.wf);
  cdna5::Operand pair(64, cdna5::OperandType::OPR_SRC, 270);
  pair.set_vgpr_msb_role(VgprMsbRole::Src0);
  for (uint32_t reg : {14u, 15u, 270u, 271u}) {
    fx.cu->write_vgpr(fx.vgpr_base() + reg, 5, reg);
  }
  const auto declined = [&](const Operand &operand) {
    auto words = registers.try_read_ordinary_vgprs<2>(operand);
    EXPECT_EQ(words[0], nullptr);
    EXPECT_EQ(words[1], nullptr);
  };
  declined(pair);
  fx.cu->set_plugin_group(nullptr);
  for (uint8_t bank : {0, 1}) {
    fx.wf->set_vgpr_msb_mode(bank);
    auto words = registers.try_read_ordinary_vgprs<2>(pair);
    ASSERT_NE(words[0], nullptr);
    ASSERT_NE(words[1], nullptr);
    EXPECT_EQ(words[0][5], 14u + bank * 256u);
    EXPECT_EQ(words[1][5], 15u + bank * 256u);
  }
  cdna5::Operand partial(64, cdna5::OperandType::OPR_SRC, 271);
  partial.set_vgpr_msb_role(VgprMsbRole::Src0);
  declined(partial);
  fx.wf->set_vgpr_msb_mode(0);
  ++pair.encoding_value_;
  declined(pair);
}

TEST(RegisterAccessTest, ArithmeticInputWordHonorsSelectorsMasksAndObservation) {
  Fixture fx(IsaFamily::Cdna5, kSgprsPerWave, 1, 512);
  ASSERT_NE(fx.wf, nullptr);
  RegisterAccess registers(*fx.wf);
  cdna5::Operand source(32, cdna5::OperandType::OPR_SRC, 259);
  source.set_vgpr_msb_role(VgprMsbRole::Src0);
  cdna5::Operand pair(64, cdna5::OperandType::OPR_VGPR, 3);
  ++pair.encoding_value_;
  pair.size_bits_ = 32;
  for (uint32_t reg : {3u, 4u, 259u}) {
    fx.cu->write_vgpr(fx.vgpr_base() + reg, 5, reg);
  }
  for (bool observe : {false, true}) {
    fx.cu->set_plugin_group(observe ? fx.plugin_group : nullptr);
    const auto check = [&](const Operand &operand, uint32_t reg, uint8_t bytes = 0xf) {
      fx.plugin->reads.clear();
      arith::VectorInput32 input(registers, *fx.wf, operand, 1u << 5, bytes);
      EXPECT_EQ(input.data[5], reg);
      ASSERT_EQ(fx.plugin->reads.size(), observe ? 1u : 0u);
      if (observe) {
        EXPECT_EQ(fx.plugin->reads.front().physical_reg, fx.vgpr_base() + reg);
        EXPECT_EQ(fx.plugin->reads.front().lane_mask, 1u << 5);
      }
    };
    check(source, 3);
    check(source, 3, 0x3);
    check(pair, 4);
    fx.wf->set_vgpr_msb_mode(1);
    check(source, 259);
    fx.wf->set_vgpr_msb_mode(0);
  }
}

TEST(RegisterAccessTest, CdnaValuAllocationRedirectsSourcesAndSuppressesEveryResult) {
  for (const auto arch : {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                          rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    for (bool split : {false, true}) {
      if (split && arch == rocjitsu::IsaFamily::Cdna1) {
        continue;
      }
      SCOPED_TRACE(split);
      Fixture fx(arch, kSgprsPerWave, 1, 64, 64, split ? 16 : 8);
      ASSERT_NE(fx.wf, nullptr);
      if (split) {
        fx.wf->set_accum_vgpr_base(8);
      }
      constexpr uint64_t code = 0x1000;
      fx.wf->pc = code;
      fx.wf->set_exec(1);
      fx.wf->set_vcc(0);
      fx.cu->write_vgpr(fx.vgpr_base(), 0, 0xcafef00du);
      fx.cu->write_vgpr(fx.vgpr_base() + 12, 0, 0x5eed5eedu);
      fx.gpu_mem.write32(code, 0x7e02030cu);     // v_mov_b32 v1, v12
      fx.gpu_mem.write32(code + 4, 0x32180501u); // v_add_co_u32 v12, vcc, v1, v2
      ASSERT_TRUE(fx.cu->step());
      EXPECT_EQ(fx.cu->read_vgpr(fx.vgpr_base() + 1, 0), 0xcafef00du);
      fx.cu->write_vgpr(fx.vgpr_base() + 1, 0, 0xffffffffu);
      fx.cu->write_vgpr(fx.vgpr_base() + 2, 0, 1);
      ASSERT_TRUE(fx.cu->step());
      EXPECT_EQ(fx.cu->read_vgpr(fx.vgpr_base() + 12, 0), 0x5eed5eedu);
      EXPECT_EQ(fx.wf->vcc(), 0u);
    }
  }
}

// The VALU discard decision follows the ordinary VGPR bank for every destination register,
// including a two-word result that crosses the end of the allocation, a destination moved by
// GPR indexing, and an allocation split by an accumulator bank.
TEST(RegisterAccessTest, CdnaValuDiscardFollowsTheBankForEveryDestinationRegister) {
  constexpr uint32_t kOrdinaryVgprs = 8;
  for (const auto arch :
       {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    for (bool split : {false, true}) {
      if (split && arch == rocjitsu::IsaFamily::Cdna1) {
        continue;
      }
      SCOPED_TRACE(split);
      Fixture fx(arch, kSgprsPerWave, 1, 64, 64, split ? 2 * kOrdinaryVgprs : kOrdinaryVgprs);
      ASSERT_NE(fx.wf, nullptr);
      if (split) {
        fx.wf->set_accum_vgpr_base(kOrdinaryVgprs);
      }
      for (uint32_t index : {0u, 3u}) {
        SCOPED_TRACE(index);
        // M0[15:12] bit 3 applies the M0[7:0] index to the destination.
        fx.wf->set_mode_raw(index ? Wavefront::GPR_IDX_EN_BIT : 0u);
        fx.wf->set_m0(index | (0x8u << 12));
        ASSERT_EQ(fx.wf->gpr_idx_en(), index != 0);
        for (uint32_t reg = 0; reg < 256; ++reg) {
          SCOPED_TRACE(reg);
          const uint32_t mov[] = {0x7e000300u | (reg << 17), 0}; // v_mov_b32 vREG, v0
          auto one_word = decoder->decode(mov);
          ASSERT_TRUE(one_word.succeeded());
          ASSERT_EQ(std::string_view(one_word.value()->mnemonic()), "v_mov_b32_e32");
          EXPECT_EQ(fx.wf->discards_valu_result(*one_word.value()),
                    reg + index + 1 > kOrdinaryVgprs);
          const uint32_t add[] = {0xd2800000u | reg, 0x00020100u}; // v_add_f64 vREG, v0, v0
          auto two_words = decoder->decode(add);
          ASSERT_TRUE(two_words.succeeded());
          ASSERT_EQ(std::string_view(two_words.value()->mnemonic()), "v_add_f64");
          EXPECT_EQ(fx.wf->discards_valu_result(*two_words.value()),
                    reg + index + 2 > kOrdinaryVgprs);
        }
      }
    }
  }
}

TEST(RegisterAccessTest, RdnaValuDiscardAtIssueUsesTheWaveAllocation) {
  for (auto arch : {IsaFamily::Rdna1, IsaFamily::Rdna2, IsaFamily::Rdna3, IsaFamily::Rdna3_5,
                    IsaFamily::Rdna4}) {
    SCOPED_TRACE(arch);
    Fixture fx(arch, kSgprsPerWave, 1, 64, 32, 8);
    ASSERT_NE(fx.wf, nullptr);
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    for (uint32_t reg : {7u, 8u}) {
      const uint32_t mov[] = {0x7e000300u | (reg << 17), 0}; // v_mov_b32 vREG, v0
      auto decoded = decoder->decode(mov);
      ASSERT_TRUE(decoded.succeeded());
      EXPECT_EQ(fx.wf->discards_valu_result(*decoded.value()), reg >= 8);
    }
  }
}

TEST(RegisterAccessTest, OutOfRangeScalarWritesDoNotAcquirePendingDestinations) {
  constexpr uint64_t code = 0x1000, data = 0x4000;
  for (const auto arch : {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                          rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    for (unsigned count : {16u, 24u, 104u}) {
      for (unsigned dst : {9u, 26u, 40u}) {
        for (bool indexed : {false, true}) {
          for (bool waited : {false, true}) {
            SCOPED_TRACE(testing::Message() << "sgprs " << count << " destination " << dst
                                            << " indexed " << indexed << " waited " << waited);
            Fixture fx(arch, count);
            ASSERT_NE(fx.wf, nullptr);
            fx.l2.set_backing_memory(&fx.gpu_mem);
            fx.wf->pc = code;
            fx.wf->set_m0(1);
            fx.wf->debug_write_sgpr(4, data);
            fx.wf->debug_write_sgpr(5, 0);
            fx.wf->debug_write_sgpr(7, 0x77777777);
            fx.cu->write_sgpr(fx.sgpr_base() + dst, 0xcafecafe);
            fx.gpu_mem.write32(data, 17);
            fx.gpu_mem.write32(code, 0xc0020002u | (dst << 6)); // s_load_dword sdst, s[4:5], 0
            fx.gpu_mem.write32(code + 4, 0);
            if (waited) {
              fx.gpu_mem.write32(code + 8, 0xbf8cc07f); // s_waitcnt lgkmcnt(0)
            }
            const unsigned encoded_dst = indexed ? dst - 1 : dst;
            const uint32_t mov = indexed ? 0xbe802c07u : 0xbe800007u;
            fx.gpu_mem.write32(code + (waited ? 12 : 8), mov | (encoded_dst << 16));
            ASSERT_TRUE(fx.cu->step());
            const bool allocated = dst < ((count + 15u) & ~15u);
            if (!allocated) {
              EXPECT_EQ(fx.cu->read_sgpr(fx.sgpr_base() + dst), 0xcafecafeu);
            }
            if (waited) {
              ASSERT_TRUE(fx.cu->step());
              EXPECT_EQ(fx.cu->read_sgpr(fx.sgpr_base() + dst), allocated ? 17u : 0xcafecafeu);
            }
            ASSERT_TRUE(fx.cu->step());
            EXPECT_EQ(fx.cu->memory_wait_diagnostic_count(), unsigned(allocated && !waited));
            EXPECT_EQ(fx.cu->read_sgpr(fx.sgpr_base() + dst),
                      allocated ? 0x77777777u : 0xcafecafeu);
          }
        }
      }
    }
  }
}

TEST(RegisterAccessTest, UnallocatedScalarSourceWaitsForSgprZero) {
  constexpr uint64_t code = 0x1000, data = 0x4000;
  constexpr uint32_t loaded = 0x12345678, original = 0x89abcdef;
  constexpr uint32_t mov = 0xbe860028;     // s_mov_b32 s6, s40
  constexpr uint32_t movrels = 0xbe862a27; // s_movrels_b32 s6, s39 with M0=1
  constexpr uint32_t cndmask = 0xd1000003; // v_cndmask_b32_e64 v3, v4, v5, s[40:41]
  struct Consumer {
    uint32_t opcode;
    unsigned load_word;
  };
  for (unsigned count : {16u, 64u}) {
    for (auto [opcode, load_word] : {Consumer{mov, 0}, {movrels, 0}, {cndmask, 0}, {cndmask, 1}}) {
      const bool mask = opcode == cndmask;
      for (bool wait : {false, true}) {
        SCOPED_TRACE(testing::Message() << "sgprs=" << count << ", wait=" << wait
                                        << ", opcode=" << opcode << ", load word=" << load_word);
        Fixture fx(rocjitsu::IsaFamily::Cdna2, count);
        ASSERT_NE(fx.wf, nullptr);
        fx.l2.set_backing_memory(&fx.gpu_mem);
        fx.wf->pc = code;
        fx.wf->set_m0(1);
        fx.wf->set_exec((uint64_t{1} << 32) | 1);
        fx.wf->debug_write_sgpr(0, 0);
        fx.wf->debug_write_sgpr(1, 1);
        for (unsigned lane : {0u, 32u}) {
          fx.cu->write_vgpr(fx.vgpr_base() + 4, lane, 11);
          fx.cu->write_vgpr(fx.vgpr_base() + 5, lane, 22);
        }
        fx.wf->debug_write_sgpr(4, data);
        fx.wf->debug_write_sgpr(5, 0);
        fx.cu->write_sgpr(fx.sgpr_base() + 40, original);
        fx.cu->write_sgpr(fx.sgpr_base() + 41, 0);
        fx.gpu_mem.write32(data, loaded);
        fx.gpu_mem.write32(code, 0xc0020002 | (load_word << 6)); // s_load_dword s0 or s1, s[4:5], 0
        fx.gpu_mem.write32(code + 4, 0);
        if (wait) {
          fx.gpu_mem.write32(code + 8, 0xbf8cc07f); // s_waitcnt lgkmcnt(0)
        }
        const auto consumer = code + (wait ? 12 : 8);
        fx.gpu_mem.write32(consumer, opcode);
        if (mask) {
          fx.gpu_mem.write32(consumer + 4, 0x00a20b04);
        }
        ASSERT_TRUE(fx.cu->step());
        if (wait) {
          ASSERT_TRUE(fx.cu->step());
        }
        ASSERT_TRUE(fx.cu->step());
        if (mask) {
          EXPECT_EQ(fx.cu->read_vgpr(fx.vgpr_base() + 3, 0), count == 16 ? 11u : 22u);
          EXPECT_EQ(fx.cu->read_vgpr(fx.vgpr_base() + 3, 32),
                    count == 16 && load_word == 0 ? 22u : 11u);
        } else {
          EXPECT_EQ(fx.wf->debug_read_sgpr(6), count == 16 ? loaded : original);
        }
        EXPECT_EQ(fx.cu->memory_wait_diagnostic_count(), unsigned(count == 16 && !wait));
      }
    }
  }
}

TEST(RegisterAccessTest, Gfx942WaitsTrackNamedAndBackingScalarRegisters) {
  constexpr uint64_t code = 0x1000, data = 0x4000;
  constexpr uint32_t loaded = 0x12345678;
  struct Selectors {
    unsigned load, read;
  };
  // With 16 allocated SGPRs FLAT_SCRATCH is s[10:11] and VCC is s[14:15].
  for (auto [load, read] : {Selectors{10, 102},
                            {102, 10},
                            {11, 103},
                            {103, 11},
                            {14, 106},
                            {106, 14},
                            {15, 107},
                            {107, 15},
                            {14, 12}}) {
    for (bool wait : {false, true}) {
      SCOPED_TRACE(testing::Message() << "load=" << load << ", read=" << read << ", wait=" << wait);
      Fixture fx(rocjitsu::IsaFamily::Cdna3, 16);
      ASSERT_NE(fx.wf, nullptr);
      fx.l2.set_backing_memory(&fx.gpu_mem);
      fx.wf->pc = code;
      fx.wf->debug_write_sgpr(4, data);
      fx.wf->debug_write_sgpr(5, 0);
      fx.wf->debug_write_sgpr(12, 17);
      fx.gpu_mem.write32(data, loaded);
      fx.gpu_mem.write32(code, 0xc0020002 | (load << 6)); // s_load_dword SDATA, s[4:5], 0
      fx.gpu_mem.write32(code + 4, 0);
      if (wait) {
        fx.gpu_mem.write32(code + 8, 0xbf8cc07f); // s_waitcnt lgkmcnt(0)
      }
      fx.gpu_mem.write32(code + (wait ? 12 : 8), 0xbe860000 | read); // s_mov_b32 s6, SSRC0
      ASSERT_TRUE(fx.cu->step());
      if (wait) {
        ASSERT_TRUE(fx.cu->step());
      }
      ASSERT_TRUE(fx.cu->step());
      EXPECT_EQ(fx.wf->debug_read_sgpr(6), read == 12 ? 17u : loaded);
      EXPECT_EQ(fx.cu->memory_wait_diagnostic_count(), unsigned(read != 12 && !wait));
    }
  }
}

TEST(RegisterAccessTest, DeferredScalarLoadChecksTtmpDependenciesAtIssuePrivilege) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    Fixture fx(arch);
    ASSERT_NE(fx.wf, nullptr);
    auto &wave = *fx.wf;
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    constexpr uint32_t address = 0x4080, payload = 0xbeef, sentinel = 0x11223344;
    fx.l2.set_backing_memory(&fx.gpu_mem);
    fx.gpu_mem.write32(0, 0xf00d);
    fx.gpu_mem.write32(address, payload);
    // S_LOAD_DWORD / S_LOAD_B32 ttmp2, ttmp[0:1], 0.
    const auto words =
        arch == rocjitsu::IsaFamily::Cdna4
            ? cdna4::build_smem(cdna4::kSLoadDwordSmem, {.sbase = 54, .sdata = 110})
            : rdna3::build_smem(rdna3::kSLoadB32Smem, {.sbase = 54, .sdata = 110, .soffset = 124});
    unsigned hazards = 0;
    auto &scoreboard = wave.ensure_memory_wait_scoreboard();
    scoreboard.bind(0x100, &hazards, [](void *count, const MemoryWaitScoreboard::Hazard &) {
      ++*static_cast<unsigned *>(count);
    });
    for (bool privileged : {false, true}) {
      SCOPED_TRACE(testing::Message() << "arch=" << arch << " privileged=" << privileged);
      wave.set_in_trap_handler(privileged);
      wave.set_ttmp(0, address);
      wave.set_ttmp(1, 0);
      wave.set_ttmp(2, sentinel);
      auto inst = std::unique_ptr<Instruction>(decode_valid(*decoder, words.data()));
      ASSERT_NE(inst, nullptr);
      hazards = 0;
      scoreboard.clear();
      scoreboard.add({scoreboard.issue(WaitCounterKind::Ds),
                      0x80,
                      ~uint64_t{0},
                      {RegClass::TTMP, 0, 2},
                      WaitCounterKind::Ds,
                      0xf});
      scoreboard.check_instruction(*inst, wave);
      EXPECT_EQ(hazards, unsigned(privileged));
      ASSERT_TRUE(fx.cu->execute_instruction(inst.get(), wave).succeeded());
      const auto *request = inst->data_as<ScalarMemState>();
      ASSERT_NE(request, nullptr);
      EXPECT_EQ(request->addr, privileged ? address : 0u);
      const auto storage =
          privileged ? ScalarRegisterStorage::TTMP : ScalarRegisterStorage::DISCARD;
      EXPECT_EQ(request->dst_register.storage, storage);
      const auto source = resolve_scalar_register_range(wave, 108, 2);
      ASSERT_TRUE(source.has_value());
      EXPECT_EQ(source->storage, storage);
      wave.set_in_trap_handler(!privileged);
      ScalarMemPipeline pipeline(&fx.cu->l1_scalar());
      ASSERT_EQ(pipeline.issue(inst.release(), wave), VmAccessOutcome::Complete);
      EXPECT_EQ(wave.ttmp(2), privileged ? payload : sentinel);
    }
  }
}

TEST(RegisterAccessTest, Vgpr64AccessRequiresOneOwnerForCompleteRange) {
  Fixture fx(rocjitsu::IsaFamily::Cdna4, kSgprsPerWave, /*wavefront_slots=*/2);
  ASSERT_NE(fx.wf, nullptr);
  auto *adjacent_wave = fx.cu->dispatch_wf(/*wg_id=*/1, /*pc=*/0, kSgprsPerWave, kVgprsPerWave);
  ASSERT_NE(adjacent_wave, nullptr);
  ASSERT_EQ(adjacent_wave->vgpr_alloc().base, fx.vgpr_base() + fx.cu->vgpr_allocation_block_size());

  const uint32_t boundary = adjacent_wave->vgpr_alloc().base - 1;
  constexpr uint32_t kLane = 0;
  constexpr uint32_t kLowSentinel = 0xA5A5A5A5u;
  constexpr uint32_t kAdjacentSentinel = 0x11112222u;
  fx.cu->write_vgpr(boundary, kLane, kLowSentinel);
  fx.cu->write_vgpr(adjacent_wave->vgpr_alloc().base, kLane, kAdjacentSentinel);

  RegisterAccess wave_registers(*fx.wf);
  wave_registers.write_vgpr64(boundary, kLane, 0x3333444455556666ull);
  EXPECT_EQ(wave_registers.read_vgpr64(boundary, kLane), 0u);

  RegisterAccess inferred_registers(*fx.cu);
  inferred_registers.write_vgpr64(boundary, kLane, 0x777788889999AAAAll);
  EXPECT_EQ(inferred_registers.read_vgpr64(boundary, kLane), 0u);

  EXPECT_EQ(fx.cu->read_vgpr_storage(boundary, kLane), kLowSentinel);
  EXPECT_EQ(fx.cu->read_vgpr_storage(adjacent_wave->vgpr_alloc().base, kLane), kAdjacentSentinel);
  EXPECT_TRUE(fx.plugin->writes.empty());
  EXPECT_TRUE(fx.plugin->reads.empty());
}

TEST(RegisterAccessTest, D16XyzStoreRequiresOneOwnerForBothVgprs) {
  constexpr uint32_t vgprs = 32;
  Fixture fx(rocjitsu::IsaFamily::Rdna4, kSgprsPerWave, /*wavefront_slots=*/2, vgprs);
  ASSERT_NE(fx.wf, nullptr);
  auto *neighbor = fx.cu->dispatch_wf(/*wg_id=*/1, /*pc=*/0, kSgprsPerWave, vgprs);
  ASSERT_NE(neighbor, nullptr);
  ASSERT_EQ(neighbor->vgpr_alloc().base, fx.vgpr_base() + vgprs);
  fx.wf->set_exec(1);
  constexpr uint8_t format = 46;                   // 8_8_8_8_UINT.
  fx.cu->write_sgpr(fx.sgpr_base() + 5, 4u << 16); // Four-byte stride.
  fx.cu->write_sgpr(fx.sgpr_base() + 6, 1);        // One record.
  fx.cu->write_sgpr(fx.sgpr_base() + 7, format << 12);
  fx.cu->write_vgpr(fx.vgpr_base() + 30, 0, 0x00220011);
  fx.cu->write_vgpr(fx.vgpr_base() + 31, 0, 0x00440033);
  fx.cu->write_vgpr(neighbor->vgpr_alloc().base, 0, 0x00660055);

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  auto store = [&](uint8_t vdata, std::array<uint8_t, 3> xyz) {
    const auto words = rdna4::build_vbuffer(
        rdna4::kTbufferStoreD16FormatXyzVbuffer,
        {.soffset = rdna4::OPR_SREG_M0_NULL, .vdata = vdata, .rsrc = 4, .format = format});
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    ASSERT_TRUE(fx.cu->execute_instruction(inst.get(), *fx.wf).succeeded());
    const auto *state = inst->data_as<VectorMemState>();
    ASSERT_NE(state, nullptr);
    ASSERT_EQ(state->lane_mask, 1u);
    ASSERT_GE(state->store_data.size(), xyz.size());
    for (size_t i = 0; i < xyz.size(); ++i) {
      EXPECT_EQ(state->store_data[i], xyz[i]);
    }
  };

  store(30, {0x11, 0x22, 0x33});
  ASSERT_EQ(fx.plugin->reads.size(), 2u);
  EXPECT_EQ(fx.plugin->reads[0].physical_reg, fx.vgpr_base() + 30);
  EXPECT_EQ(fx.plugin->reads[0].byte_mask, ExecutionPlugin::kFullByteMask);
  EXPECT_EQ(fx.plugin->reads[1].physical_reg, fx.vgpr_base() + 31);
  EXPECT_EQ(fx.plugin->reads[1].byte_mask, ExecutionPlugin::kLowHalfByteMask);

  fx.plugin->reads.clear();
  store(31, {0, 0, 0});
  EXPECT_TRUE(fx.plugin->reads.empty());
}

TEST(RegisterAccessTest, DeniedMultiRegisterReadRegionReturnsBoundedZeros) {
  Fixture fx(rocjitsu::IsaFamily::Cdna4, kSgprsPerWave, /*wavefront_slots=*/2);
  ASSERT_NE(fx.wf, nullptr);
  auto *adjacent_wave = fx.cu->dispatch_wf(/*wg_id=*/1, /*pc=*/0, kSgprsPerWave, kVgprsPerWave);
  ASSERT_NE(adjacent_wave, nullptr);

  const uint32_t boundary = adjacent_wave->vgpr_alloc().base - 1;
  auto region = RegisterAccess(*fx.wf).read_vgpr_region(boundary, /*reg_count=*/2, /*lane_mask=*/1);
  EXPECT_FALSE(region.valid());

  std::vector<uint32_t> copied(2 * fx.wf->wf_size(), 0xA5A5A5A5u);
  ASSERT_TRUE((region.copy_to(copied)).succeeded());
  for (uint32_t value : copied) {
    EXPECT_EQ(value, 0u);
  }

  uint32_t visited = 0;
  ASSERT_TRUE(region
                  .for_each([&](std::span<const uint32_t> lanes) {
                    ++visited;
                    ASSERT_EQ(lanes.size(), fx.wf->wf_size());
                    for (uint32_t value : lanes) {
                      EXPECT_EQ(value, 0u);
                    }
                  })
                  .succeeded());
  EXPECT_EQ(visited, 2u);
}

// Empty arithmetic inputs must not materialize uniform sources as a side effect.
TEST(RegisterAccessTest, ArithmeticInputsWithNoLanesDoNotReadScalarSources) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  RegisterAccess registers(*fx.wf);
  cdna4::Operand source(32, cdna4::OperandType::OPR_SRC, 8);
  fx.cu->write_sgpr(fx.sgpr_base() + 8, 0x12345678u);
  fx.cu->write_sgpr(fx.sgpr_base() + 9, 0xabcdef01u);
  arith::VectorInput32 narrow(registers, *fx.wf, source, 0);
  source.size_bits_ = 64;
  arith::VectorInput64 wide(registers, *fx.wf, source, 0);
  EXPECT_TRUE(fx.plugin->sgpr_reads.empty());
  for (uint32_t lane = 0; lane < fx.wf->wf_size(); ++lane) {
    EXPECT_EQ(narrow.data[lane], 0u);
    EXPECT_EQ(wide.data[0][lane], 0u);
    EXPECT_EQ(wide.data[1][lane], 0u);
  }
}

TEST(RegisterAccessTest, ZeroLaneMaskDoesNotMeanOwnershipDenial) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);

  auto region =
      RegisterAccess(*fx.wf).read_vgpr_region(fx.vgpr_base(), /*reg_count=*/1, /*lane_mask=*/0);
  EXPECT_TRUE(region.valid());
  EXPECT_TRUE(region.empty());
  EXPECT_EQ(region.lane(/*relative_reg=*/0, /*lane=*/0), 0u);
  EXPECT_TRUE(fx.plugin->reads.empty());
}

TEST(RegisterAccessTest, ExplicitWaveSgprAccessUsesReservedPhysicalBlock) {
  constexpr uint32_t kRequestedSgprs = 40;
  Fixture fx(rocjitsu::IsaFamily::Cdna4, kRequestedSgprs);
  ASSERT_NE(fx.wf, nullptr);

  const uint32_t compiler_temporary = fx.sgpr_base() + kRequestedSgprs;
  ASSERT_LT(compiler_temporary, fx.sgpr_base() + fx.cu->sgpr_allocation_block_size());
  fx.cu->write_sgpr(compiler_temporary, 0x11223344u);
  EXPECT_TRUE(fx.plugin->sgpr_writes.empty());

  RegisterAccess regs(*fx.wf);
  EXPECT_EQ(regs.read_sgpr(compiler_temporary), 0x11223344u);
  ASSERT_EQ(fx.plugin->sgpr_reads.size(), 1u);
  EXPECT_EQ(fx.plugin->sgpr_reads[0], compiler_temporary);
  EXPECT_EQ(fx.plugin->sgpr_read_wavefronts[0], fx.wf);

  ASSERT_TRUE(regs.write_sgpr(compiler_temporary, 0x55667788u).succeeded());
  ASSERT_EQ(fx.plugin->sgpr_writes.size(), 1u);
  EXPECT_EQ(fx.plugin->sgpr_writes[0], compiler_temporary);
  EXPECT_EQ(fx.plugin->sgpr_write_wavefronts[0], fx.wf);
  EXPECT_EQ(fx.cu->read_sgpr_storage(compiler_temporary), 0x55667788u);

  fx.plugin->sgpr_reads.clear();
  fx.plugin->sgpr_read_wavefronts.clear();
  EXPECT_EQ(RegisterAccess(*fx.cu).read_sgpr(compiler_temporary), 0x55667788u);
  ASSERT_EQ(fx.plugin->sgpr_reads.size(), 1u);
  EXPECT_EQ(fx.plugin->sgpr_reads[0], compiler_temporary);
  EXPECT_EQ(fx.plugin->sgpr_read_wavefronts[0], fx.wf);
}

TEST(RegisterAccessTest, ReleasedWaveCannotOwnReallocatedRegisterBlock) {
  Fixture fx(rocjitsu::IsaFamily::Cdna4, kSgprsPerWave, /*wavefront_slots=*/2);
  ASSERT_NE(fx.wf, nullptr);
  auto *released_wave = fx.cu->dispatch_wf(/*wg_id=*/1, /*pc=*/0, kSgprsPerWave, kVgprsPerWave);
  ASSERT_NE(released_wave, nullptr);

  constexpr uint32_t kLane = 0;
  constexpr uint32_t kSgprSentinel = 0x11223344u;
  constexpr uint32_t kVgprSentinel = 0x55667788u;
  const uint32_t live_sgpr = fx.wf->sgpr_alloc().base;
  const uint32_t live_vgpr = fx.wf->vgpr_alloc().base;
  fx.cu->write_sgpr(live_sgpr, kSgprSentinel);
  fx.cu->write_vgpr(live_vgpr, kLane, kVgprSentinel);

  released_wave->reset();
  ASSERT_EQ(released_wave->sgpr_alloc().count, 0u);
  ASSERT_EQ(released_wave->vgpr_alloc().count, 0u);

  RegisterAccess released_access(*released_wave);
  // Ownership rejection is checked through unchanged storage below.
  (void)released_access.write_sgpr(live_sgpr, 0xAABBCCDDu);
  released_access.write_vgpr(live_vgpr, kLane, 0xDDEEFF00u);

  EXPECT_EQ(fx.cu->read_sgpr_storage(live_sgpr), kSgprSentinel);
  EXPECT_EQ(fx.cu->read_vgpr_storage(live_vgpr, kLane), kVgprSentinel);
  EXPECT_TRUE(fx.plugin->sgpr_writes.empty());
  EXPECT_TRUE(fx.plugin->writes.empty());
}

TEST(RegisterAccessTest, FreeWavefrontClearsPhysicalOwnerMaps) {
  constexpr uint32_t kRequestedSgprs = 40;
  Fixture fx(rocjitsu::IsaFamily::Cdna4, kRequestedSgprs);
  ASSERT_NE(fx.wf, nullptr);

  const uint32_t sgpr = fx.sgpr_base() + kRequestedSgprs;
  const uint32_t vgpr = fx.vgpr_base() + 3;
  fx.cu->write_sgpr(sgpr, 0x12345678u);
  fx.cu->write_vgpr(vgpr, /*lane=*/0, 0x87654321u);

  EXPECT_EQ(RegisterAccess(*fx.cu).read_sgpr(sgpr), 0x12345678u);
  EXPECT_EQ(RegisterAccess(*fx.cu).read_vgpr(vgpr, /*lane=*/0), 0x87654321u);
  ASSERT_EQ(fx.plugin->sgpr_reads.size(), 1u);
  ASSERT_EQ(fx.plugin->reads.size(), 1u);

  fx.cu->free_wavefront_resources(*fx.wf);
  fx.plugin->sgpr_reads.clear();
  fx.plugin->sgpr_read_wavefronts.clear();
  fx.plugin->reads.clear();

  (void)RegisterAccess(*fx.cu).read_sgpr(sgpr);
  (void)RegisterAccess(*fx.cu).read_vgpr(vgpr, /*lane=*/0);
  EXPECT_TRUE(fx.plugin->sgpr_reads.empty());
  EXPECT_TRUE(fx.plugin->reads.empty());
}

TEST(RegisterAccessTest, PublicOperandChunkReadObservesReadWindow) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  uint32_t base = fx.vgpr_base();
  constexpr uint32_t logical_vgpr = 13;
  for (uint32_t lane = 0; lane < fx.wf->wf_size(); ++lane) {
    fx.cu->write_vgpr(base + logical_vgpr, lane, 0xCAFE0000u | lane);
  }

  cdna4::Operand src(32, cdna4::OperandType::OPR_SRC_VGPR, 256 + logical_vgpr);
  uint32_t out[3] = {};
  RegisterAccess regs(*fx.wf);
  regs.read_chunk(src, /*lane_base=*/4, /*count=*/3, out);

  ASSERT_EQ(fx.plugin->reads.size(), 1u);
  EXPECT_EQ(fx.plugin->reads[0].physical_reg, base + logical_vgpr);
  EXPECT_EQ(fx.plugin->reads[0].lane_mask, 0x70u);
  EXPECT_EQ(fx.plugin->reads[0].byte_mask, 0xFu);
  EXPECT_EQ(out[0], 0xCAFE0004u);
  EXPECT_EQ(out[1], 0xCAFE0005u);
  EXPECT_EQ(out[2], 0xCAFE0006u);
}

TEST(RegisterAccessTest, WriteChunkObservesWriteWindow) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  uint32_t base = fx.vgpr_base();
  constexpr uint32_t logical_vgpr = 15;

  cdna4::Operand dst(32, cdna4::OperandType::OPR_VGPR, logical_vgpr);
  uint32_t values[4] = {0x10u, 0x11u, 0x12u, 0x13u};
  RegisterAccess regs(*fx.wf);
  regs.write_chunk(dst, /*lane_base=*/6, /*count=*/4, values, /*lane_mask=*/0b1011);

  ASSERT_EQ(fx.plugin->writes.size(), 1u);
  EXPECT_EQ(fx.plugin->writes[0].physical_reg, base + logical_vgpr);
  EXPECT_EQ(fx.plugin->writes[0].lane_mask, 0b1011u << 6);
  EXPECT_EQ(fx.cu->read_vgpr(base + logical_vgpr, 6), 0x10u);
  EXPECT_EQ(fx.cu->read_vgpr(base + logical_vgpr, 7), 0x11u);
  EXPECT_EQ(fx.cu->read_vgpr(base + logical_vgpr, 8), 0u);
  EXPECT_EQ(fx.cu->read_vgpr(base + logical_vgpr, 9), 0x13u);
}

TEST(RegisterAccessTest, ScopedVgprWriteMaskSuppressesScalarLaneCommits) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  constexpr uint32_t logical_vgpr = 21;
  const uint32_t reg = fx.vgpr_base() + logical_vgpr;
  cdna4::Operand dst(32, cdna4::OperandType::OPR_VGPR, logical_vgpr);

  {
    amdgpu::dpp::ScopedVgprWriteMask write_mask;
    write_mask.bind(*fx.wf, uint64_t{1} << 7);
    RegisterAccess(*fx.wf).write_lane(dst, 6, 0xAAAAu);
    RegisterAccess(*fx.wf).write_lane(dst, 7, 0xBBBBu);
  }

  ASSERT_EQ(fx.plugin->writes.size(), 1u);
  EXPECT_EQ(fx.plugin->writes[0].lane_mask, uint64_t{1} << 7);
  EXPECT_EQ(fx.cu->read_vgpr(reg, 6), 0u);
  EXPECT_EQ(fx.cu->read_vgpr(reg, 7), 0xBBBBu);

  RegisterAccess(*fx.wf).write_lane(dst, 6, 0xCCCCu);
  EXPECT_EQ(fx.cu->read_vgpr(reg, 6), 0xCCCCu);
}

TEST(RegisterAccessTest, MaterializedWave32TuplesSpanChunksOnlyWithinTheirOwner) {
  Fixture fx(IsaFamily::Cdna5, kSgprsPerWave, 2);
  ASSERT_NE(fx.wf, nullptr);
  auto *neighbor = fx.cu->dispatch_wf(1, 0, kSgprsPerWave, kVgprsPerWave);
  ASSERT_NE(neighbor, nullptr);
  const auto first = fx.vgpr_base() + 29;
  const auto second = fx.vgpr_base() + 61;
  const auto boundary = neighbor->vgpr_alloc().base;
  for (unsigned i = 0; i < 8; ++i) {
    fx.cu->write_vgpr(first + i, 31, i);
    fx.cu->write_vgpr(boundary - 1 + i, 0, 3 * i);
  }
  RegisterAccess regs(*fx.wf);
  std::array<const uint32_t *, 8> a, b;
  unsigned calls = 0;
  auto writer = [&](uint32_t *const *d) {
    ++calls;
    for (unsigned i = 0; i < 8; ++i) {
      EXPECT_EQ(a[i][31], i);
      EXPECT_EQ(d[i], b[i]);
      EXPECT_EQ(b[i][0], 2 * i);
    }
    return 42;
  };
  fx.cu->set_plugin_group(nullptr);
  // The first input materialized both chunks through register 63. The
  // destination starts there but its last words still have no storage.
  EXPECT_FALSE(regs.try_materialized_wave32_write<8>(second, first, a, first, b, writer));
  EXPECT_EQ(calls, 0u);
  for (unsigned i = 0; i < 8; ++i) {
    fx.cu->write_vgpr(second + i, 0, 2 * i);
  }
  fx.cu->set_plugin_group(fx.plugin_group);
  EXPECT_FALSE(regs.try_materialized_wave32_write<8>(second, first, a, second, b, writer));
  fx.cu->set_plugin_group(nullptr);
  EXPECT_EQ(regs.try_materialized_wave32_write<8>(second, first, a, second, b, writer), 42);
  EXPECT_FALSE(regs.try_materialized_wave32_write<8>(boundary - 1, first, a, second, b, writer));
  EXPECT_FALSE(regs.try_materialized_wave32_write<8>(second, boundary - 1, a, second, b, writer));
  EXPECT_EQ(calls, 1u);
}

TEST(RegisterAccessTest, TiedWmmaPreservesMaskedLanesAndAccumulatorObservations) {
  for (bool observed : {false, true}) {
    Fixture fx(IsaFamily::Cdna5);
    ASSERT_NE(fx.wf, nullptr);
    fx.cu->set_plugin_group(observed ? fx.plugin_group : nullptr);
    const uint32_t base = fx.vgpr_base();
    const uint32_t dst = base + 62;
    for (uint32_t reg = 0; reg < 16; ++reg) {
      for (uint32_t lane = 0; lane < 32; ++lane) {
        fx.cu->write_vgpr(base + reg, lane, 0x3f803f80u); // Two BF16 ones.
      }
    }
    // Start with an unmaterialized accumulator, then reuse the written result.
    for (uint64_t mask : {0xffffffffu, 0xffffffffu, 0x55u}) {
      amdgpu::dpp::ScopedVgprWriteMask write_mask;
      write_mask.bind(*fx.wf, mask);
      fx.plugin->reads.clear();
      fx.plugin->writes.clear();
      arith::exec_dense_fp_matrix<8, 8, 32>(*fx.wf, rj_internal_arith_v_wmma_f32_16x16x32_bf16_w32,
                                            fx.cu->arithmetic_flags(), 0, dst, base, base + 8, dst,
                                            std::nullopt);
      ASSERT_FALSE(fx.wf->instruction_execution_failed());
      ASSERT_EQ(fx.plugin->reads.size(), observed ? 24u : 0u);
      ASSERT_EQ(fx.plugin->writes.size(), observed ? 8u : 0u);
      if (observed) {
        for (uint32_t reg = 0; reg < 8; ++reg) {
          EXPECT_EQ(fx.plugin->reads[16 + reg].physical_reg, dst + reg);
          EXPECT_EQ(fx.plugin->reads[16 + reg].lane_mask, 0xffffffffu);
          EXPECT_EQ(fx.plugin->writes[reg].lane_mask, mask);
        }
      }
    }
    // Unsupported arithmetic must leave the tied destination untouched.
    fx.plugin->writes.clear();
    arith::exec_dense_fp_matrix<8, 8, 32>(*fx.wf, rj_internal_arith_v_wmma_f32_16x16x32_bf16_w32,
                                          fx.cu->arithmetic_flags() | (1ULL << 63), 0, dst, base,
                                          base + 8, dst, std::nullopt);
    EXPECT_TRUE(fx.wf->instruction_execution_failed());
    EXPECT_TRUE(fx.plugin->writes.empty());
    fx.wf->clear_instruction_execution_error();
    for (uint32_t reg = 0; reg < 8; ++reg) {
      for (uint32_t lane = 0; lane < 32; ++lane) {
        EXPECT_EQ(std::bit_cast<float>(fx.cu->read_vgpr(dst + reg, lane)),
                  (0x55u >> lane) & 1 ? 96.0f : 64.0f);
      }
    }
  }
}

TEST(RegisterAccessTest, BulkDestinationsStayWithinTheirRegisterChunks) {
  for (const auto arch : {IsaFamily::Cdna4, IsaFamily::Cdna5}) {
    Fixture fx(arch, kSgprsPerWave, 1, 128, arch == IsaFamily::Cdna5 ? 32 : 64, 96);
    ASSERT_NE(fx.wf, nullptr);
    fx.cu->set_plugin_group(nullptr);
    RegisterAccess regs(*fx.wf);
    const uint32_t lane = fx.wf->wf_size() - 1;
    // Sweep through missing, backed and straddling tuples in both storage widths.
    for (uint32_t start = 0; start + 8 <= fx.wf->vgpr_alloc().count; ++start) {
      const uint32_t base = fx.vgpr_base() + start;
      const auto written = regs.try_bulk_write_vgprs<8>(base, 8, [&](uint32_t *const *dst) {
        for (uint32_t i = 0; i < 8; ++i) {
          dst[i][lane] = 8 * start + i;
        }
        return 0;
      });
      ASSERT_EQ(written, 0);
      for (uint32_t i = 0; i < 8; ++i) {
        EXPECT_EQ(fx.cu->read_vgpr(base + i, lane), 8 * start + i);
      }
    }
  }
}

TEST(RegisterAccessTest, IndependentWordPairRequiresPrivateMaterializedStorage) {
  Fixture fx(IsaFamily::Cdna5, kSgprsPerWave, 1, 128, 32, 96);
  ASSERT_NE(fx.wf, nullptr);
  RegisterAccess regs(*fx.wf);
  cdna5::Operand first(32, cdna5::OperandType::OPR_VGPR, 3);
  cdna5::Operand second(32, cdna5::OperandType::OPR_VGPR, 65);
  unsigned calls = 0;
  const auto writer = [&](uint32_t *const *dst, const uint32_t *const *src, uint64_t mask) {
    ++calls;
    EXPECT_EQ(mask, 2u);
    EXPECT_EQ(dst[0], src[1]);
    EXPECT_EQ(dst[1], src[0]);
    return 42;
  };
  const auto borrow = [&] {
    return regs.try_bulk_write_pair(first, second, second, first, 3, writer);
  };
  fx.cu->set_plugin_group(nullptr);
  fx.wf->set_vgpr_write_mask(2);
  fx.cu->write_vgpr(fx.vgpr_base() + 3, 1, 5);
  EXPECT_FALSE(borrow());
  fx.cu->write_vgpr(fx.vgpr_base() + 65, 1, 6);
  fx.cu->set_plugin_group(fx.plugin_group);
  EXPECT_FALSE(borrow());
  fx.cu->set_plugin_group(nullptr);
  EXPECT_EQ(borrow(), 42);
  {
    ScopedOperandDelegate redirect(second, &first);
    EXPECT_FALSE(borrow());
  }
  auto partial = first;
  partial.set_preserve_unwritten_bytes();
  partial.set_register_byte_mask(ExecutionPlugin::kLowHalfByteMask);
  EXPECT_FALSE(regs.try_bulk_write_pair(partial, second, second, first, 3, writer));
  fx.cu->free_wavefront_resources(*fx.wf);
  EXPECT_FALSE(borrow());
  EXPECT_EQ(calls, 1u);
}

TEST(RegisterAccessTest, ScopedVgprWriteMaskSuppressesBulkCommits) {
  {
    Fixture fx;
    ASSERT_NE(fx.wf, nullptr);
    constexpr uint32_t logical_vgpr = 22;
    constexpr uint64_t requested_lanes = 0b1111;
    constexpr uint64_t committed_lanes = 0b1010;
    const uint32_t reg = fx.vgpr_base() + logical_vgpr;
    cdna4::Operand dst(32, cdna4::OperandType::OPR_VGPR, logical_vgpr);

    amdgpu::dpp::ScopedVgprWriteMask write_mask;
    write_mask.bind(*fx.wf, committed_lanes);
    auto view = RegisterAccess(*fx.wf).write_operand(dst, requested_lanes);
    EXPECT_TRUE((publish_words(view, 0, 0xD00Du, requested_lanes)).succeeded());

    ASSERT_EQ(fx.plugin->writes.size(), 1u);
    EXPECT_EQ(fx.plugin->writes[0].lane_mask, committed_lanes);
    for (uint32_t lane = 0; lane < 4; ++lane) {
      const uint32_t expected = (committed_lanes & (uint64_t{1} << lane)) ? 0xD00Du : 0u;
      EXPECT_EQ(fx.cu->read_vgpr(reg, lane), expected);
    }
  }
}

TEST(RegisterAccessTest, ScopedVgprWriteMaskIntersectsAndRestoresNestedScopes) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);

  constexpr uint64_t outer_lanes = 0b111100;
  constexpr uint64_t inner_lanes = 0b101010;
  amdgpu::dpp::ScopedVgprWriteMask outer;
  outer.bind(*fx.wf, outer_lanes);
  EXPECT_EQ(fx.wf->vgpr_write_mask(), outer_lanes);

  {
    amdgpu::dpp::ScopedVgprWriteMask inner;
    inner.bind(*fx.wf, inner_lanes);
    EXPECT_EQ(fx.wf->vgpr_write_mask(), outer_lanes & inner_lanes);
  }

  EXPECT_EQ(fx.wf->vgpr_write_mask(), outer_lanes);
  outer.restore();
  EXPECT_EQ(fx.wf->vgpr_write_mask(), ~uint64_t{0});
  outer.restore();
  EXPECT_EQ(fx.wf->vgpr_write_mask(), ~uint64_t{0});
}

TEST(RegisterAccessTest, Wave32VgprWriteMaskRejectsNonExecutionLanes) {
  Fixture fx(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(fx.wf, nullptr);
  ASSERT_EQ(fx.wf->wf_size(), 32u);

  constexpr uint64_t lane_mask = 0xFFFFFFFFULL;
  EXPECT_EQ(fx.wf->vgpr_write_mask(), lane_mask);
  fx.wf->set_vgpr_write_mask(~uint64_t{0});
  EXPECT_EQ(fx.wf->vgpr_write_mask(), lane_mask);

  amdgpu::dpp::ScopedVgprWriteMask scope;
  scope.bind(*fx.wf, uint64_t{1} << 43);
  EXPECT_EQ(fx.wf->vgpr_write_mask(), 0u);
  scope.restore();
  EXPECT_EQ(fx.wf->vgpr_write_mask(), lane_mask);
}

TEST(RegisterAccessTest, Wave64DispatchExpandsVgprWriteMaskToArchitecturalWidth) {
  Fixture fx(rocjitsu::IsaFamily::Rdna4, kSgprsPerWave, /*wavefront_slots=*/1, kVgprsPerWave,
             /*wave_size=*/64);
  ASSERT_NE(fx.wf, nullptr);
  ASSERT_EQ(fx.wf->wf_size(), 64u);
  EXPECT_EQ(fx.wf->vgpr_write_mask(), ~uint64_t{0});

  rdna4::Operand destination(32, rdna4::OperandType::OPR_VGPR, 0);
  RegisterAccess(*fx.wf).write_lane(destination, 47, 0xCAFE0047u);
  EXPECT_EQ(fx.cu->read_vgpr(fx.vgpr_base(), 47), 0xCAFE0047u);
}

TEST(RegisterAccessTest, RelativeIndexingAndVgprBankWritesPreserveIndependentModeBits) {
  for (const auto arch : {IsaFamily::Cdna2, IsaFamily::Cdna4, IsaFamily::Cdna5, IsaFamily::Rdna4}) {
    Fixture fx(arch);
    ASSERT_NE(fx.wf, nullptr);
    auto &wave = *fx.wf;
    const bool supports_indexing = arch == IsaFamily::Cdna2 || arch == IsaFamily::Cdna4;
    EXPECT_FALSE(wave.gpr_idx_en());
    EXPECT_FALSE(wave.has_vgpr_index_mode());
    wave.set_mode_raw(Wavefront::GPR_IDX_EN_BIT);
    EXPECT_EQ(wave.has_vgpr_index_mode(), supports_indexing);
    EXPECT_EQ(wave.gpr_idx_en(), supports_indexing);
    wave.set_vgpr_msb_mode(0xe4);
    EXPECT_EQ(wave.vgpr_msb_mode(), 0xe4);
    EXPECT_TRUE(wave.has_vgpr_index_mode());
    EXPECT_EQ(wave.gpr_idx_en(), supports_indexing);
    EXPECT_NE(wave.mode_raw() & Wavefront::GPR_IDX_EN_BIT, 0u);
    wave.set_mode_raw(wave.mode_raw() & ~Wavefront::GPR_IDX_EN_BIT);
    EXPECT_FALSE(wave.gpr_idx_en());
    EXPECT_EQ(wave.vgpr_msb_mode(), 0xe4);
    EXPECT_TRUE(wave.has_vgpr_index_mode());
    wave.set_mode_raw(wave.mode_raw() | Wavefront::GPR_IDX_EN_BIT);
    EXPECT_EQ(wave.gpr_idx_en(), supports_indexing);
    wave.set_vgpr_msb_mode(0);
    EXPECT_EQ(wave.has_vgpr_index_mode(), supports_indexing);
    EXPECT_EQ(wave.gpr_idx_en(), supports_indexing);
    wave.set_vgpr_msb_mode(0xff);
    EXPECT_TRUE(wave.has_vgpr_index_mode());
    EXPECT_EQ(wave.vgpr_msb_mode(), 0xff);
    fx.cu->free_wavefront_resources(wave);
    EXPECT_FALSE(wave.has_vgpr_index_mode());
    EXPECT_FALSE(wave.gpr_idx_en());
    EXPECT_EQ(wave.vgpr_msb_mode(), 0);
  }
}

TEST(RegisterAccessTest, WriteViewsCannotOutliveTheirAcquiredWriteMask) {
  {
    Fixture fx;
    ASSERT_NE(fx.wf, nullptr);
    RegisterAccess regs(*fx.wf);
    const uint32_t base = fx.vgpr_base();
    constexpr uint64_t requested_lanes = 0b1111;
    constexpr uint64_t acquired_lanes = 0b0101;
    constexpr uint64_t later_lanes = 0b0001;

    auto acquire = [&](auto make_view) {
      fx.wf->clear_instruction_execution_error();
      amdgpu::dpp::ScopedVgprWriteMask scope;
      scope.bind(*fx.wf, acquired_lanes);
      return make_view();
    };
    auto store_under_later_mask = [&](auto store) {
      amdgpu::dpp::ScopedVgprWriteMask scope;
      scope.bind(*fx.wf, later_lanes);
      store();
    };
    auto expect_captured_notifications = [&](size_t first_write) {
      ASSERT_GT(fx.plugin->writes.size(), first_write);
      for (size_t i = first_write; i < fx.plugin->writes.size(); ++i) {
        EXPECT_EQ(fx.plugin->writes[i].lane_mask, acquired_lanes);
      }
    };

    cdna4::Operand dst32(32, cdna4::OperandType::OPR_VGPR, 30);
    size_t first_write = fx.plugin->writes.size();
    auto write32 = acquire([&] { return regs.write_operand(dst32, requested_lanes); });
    expect_captured_notifications(first_write);
    store_under_later_mask(
        [&] { EXPECT_TRUE((publish_words(write32, 0, 0x1111u, acquired_lanes)).succeeded()); });
    EXPECT_EQ(fx.cu->read_vgpr(base + 30, 0), 0x1111u);
    EXPECT_EQ(fx.cu->read_vgpr(base + 30, 2), 0u);
    fx.wf->clear_instruction_execution_error();
    EXPECT_TRUE((publish_words(write32, 0, 0xAAAAu, uint64_t{1} << 1)).failed());
    EXPECT_EQ(fx.wf->instruction_execution_error(),
              InstructionExecutionError::InvalidRegisterAccess);

    cdna4::Operand dst64(64, cdna4::OperandType::OPR_VGPR, 32);
    first_write = fx.plugin->writes.size();
    auto write64 = acquire([&] { return regs.write_operand_pair32(dst64, requested_lanes); });
    expect_captured_notifications(first_write);
    store_under_later_mask(
        [&] { EXPECT_TRUE((publish_wide(write64, 0, 0x2222u, acquired_lanes)).succeeded()); });
    EXPECT_EQ(fx.cu->read_vgpr(base + 32, 0), 0x2222u);
    EXPECT_EQ(fx.cu->read_vgpr(base + 32, 2), 0u);
    fx.wf->clear_instruction_execution_error();
    EXPECT_TRUE((publish_wide(write64, 0, 0xBBBBu, uint64_t{1} << 1)).failed());
    EXPECT_EQ(fx.wf->instruction_execution_error(),
              InstructionExecutionError::InvalidRegisterAccess);

    cdna4::Operand dst_pair32(64, cdna4::OperandType::OPR_VGPR, 34);
    first_write = fx.plugin->writes.size();
    auto write_pair32 =
        acquire([&] { return regs.write_operand_pair32(dst_pair32, requested_lanes); });
    expect_captured_notifications(first_write);
    store_under_later_mask([&] {
      EXPECT_TRUE(
          (publish_pair_words(write_pair32, 0, 0x3333u, 0x4444u, acquired_lanes)).succeeded());
    });
    EXPECT_EQ(fx.cu->read_vgpr(base + 34, 0), 0x3333u);
    EXPECT_EQ(fx.cu->read_vgpr(base + 35, 0), 0x4444u);
    EXPECT_EQ(fx.cu->read_vgpr(base + 34, 2), 0u);
    EXPECT_EQ(fx.cu->read_vgpr(base + 35, 2), 0u);
    fx.wf->clear_instruction_execution_error();
    EXPECT_TRUE((publish_pair_words(write_pair32, 0, 0xCCCCu, 0xDDDDu, uint64_t{1} << 1)).failed());
    EXPECT_EQ(fx.wf->instruction_execution_error(),
              InstructionExecutionError::InvalidRegisterAccess);
  }
}

// Packed-half access is a single architectural operation on either bytes 0-1
// or bytes 2-3. Reading or preserving the other half inside the 32-bit
// register file must neither expose its value nor create another callback.
TEST(RegisterAccessTest, Packed16ReadsAndWritesObserveSelectedByteHalves) {
  Fixture fx(rocjitsu::IsaFamily::Rdna4, kSgprsPerWave, 1, 8);
  ASSERT_NE(fx.wf, nullptr);
  uint32_t reg = fx.vgpr_base() + 5;
  constexpr uint32_t lane = 3;
  fx.cu->write_vgpr(reg, lane, 0xAABBCCDDu);

  rdna4::Operand low_src(16, rdna4::OperandType::OPR_VGPR, 5, /*packed_16bit_source=*/true);
  rdna4::Operand high_src(16, rdna4::OperandType::OPR_VGPR, 128 + 5,
                          /*packed_16bit_source=*/true);
  RegisterAccess regs(*fx.wf);
  EXPECT_EQ(regs.read_lane(low_src, lane), 0xCCDDu);
  EXPECT_EQ(regs.read_lane(high_src, lane), 0xAABBu);

  ASSERT_EQ(fx.plugin->reads.size(), 2u);
  EXPECT_EQ(fx.plugin->reads[0].byte_mask, ExecutionPlugin::kLowHalfByteMask);
  EXPECT_EQ(fx.plugin->reads[1].byte_mask, ExecutionPlugin::kHighHalfByteMask);

  fx.plugin->reads.clear();
  rdna4::Operand low_dst(16, rdna4::OperandType::OPR_VGPR, 5,
                         /*packed_16bit_source=*/false, /*packed_16bit_dst=*/true);
  regs.write_lane(low_dst, lane, 0x1122u);
  EXPECT_TRUE(fx.plugin->reads.empty());
  ASSERT_EQ(fx.plugin->writes.size(), 1u);
  EXPECT_EQ(fx.plugin->writes[0].byte_mask, ExecutionPlugin::kLowHalfByteMask);
  EXPECT_EQ(fx.cu->read_vgpr(reg, lane), 0xAABB1122u);

  fx.plugin->reads.clear();
  fx.plugin->writes.clear();
  rdna4::Operand high_dst(16, rdna4::OperandType::OPR_VGPR, 128 + 5,
                          /*packed_16bit_source=*/false, /*packed_16bit_dst=*/true);
  regs.write_lane(high_dst, lane, 0x3344u);
  EXPECT_TRUE(fx.plugin->reads.empty());
  ASSERT_EQ(fx.plugin->writes.size(), 1u);
  EXPECT_EQ(fx.plugin->writes[0].byte_mask, ExecutionPlugin::kHighHalfByteMask);
  EXPECT_EQ(fx.cu->read_vgpr(reg, lane), 0x33441122u);
}

TEST(RegisterAccessTest, DppRowShiftRightStagesRowsAndObservesSelectedSources) {
  for (unsigned width : {32u, 64u}) {
    Fixture fx(IsaFamily::Rdna4, kSgprsPerWave, 1, 8, width);
    ASSERT_NE(fx.wf, nullptr);
    fx.wf->set_exec(~uint64_t{0});
    const uint32_t reg = fx.vgpr_base() + 1;
    for (uint32_t lane = 0; lane < width; ++lane) {
      fx.cu->write_vgpr(reg, lane, lane + 1);
    }
    rdna4::Operand source(32, rdna4::OperandType::OPR_VGPR, 1);
    RegisterAccess regs(*fx.wf);
    for (unsigned shift = 1; shift < dpp::ROW_SIZE; ++shift) {
      const auto plan =
          dpp::make_dpp_plan(width, dpp::ROW_SHR1 + shift - 1, 15, 15, 1, 0, fx.wf->exec(), false);
      const uint64_t destinations = 0x9d86b4f0ac375e61ULL;
      uint64_t expected_reads = 0;
      fx.plugin->reads.clear();
      std::optional<StagedOperand> staged;
      dpp::apply_dpp(source, plan, destinations, staged, *fx.wf);
      ASSERT_TRUE(staged.has_value());
      for (unsigned lane = 0; lane < width; ++lane) {
        if (!(destinations & (uint64_t{1} << lane))) {
          continue;
        }
        const bool in_bounds = lane % dpp::ROW_SIZE >= shift;
        EXPECT_EQ(regs.read_lane(*staged, lane), in_bounds ? lane - shift + 1 : 0);
        if (in_bounds) {
          expected_reads |= uint64_t{1} << (lane - shift);
        }
      }
      ASSERT_EQ(fx.plugin->reads.size(), 1u);
      EXPECT_EQ(fx.plugin->reads.front().physical_reg, reg);
      EXPECT_EQ(fx.plugin->reads.front().lane_mask, expected_reads);
      EXPECT_EQ(fx.plugin->reads.front().byte_mask, ExecutionPlugin::kFullByteMask);
    }
  }
}

TEST(RegisterAccessTest, DppFullWaveControlsStageSelectedSourcesAndObserveThem) {
  // In-range permutations take the unconditional copy; the shifts keep out-of-bounds lanes.
  const uint32_t controls[] = {0x1b,
                               0x4e,
                               0xb1,
                               dpp::ROW_MIRROR,
                               dpp::ROW_HALF_MIRROR,
                               dpp::ROW_BCAST15,
                               dpp::ROW_BCAST31,
                               dpp::ROW_ROR1 + 2,
                               dpp::WF_ROL1,
                               dpp::ROW_SHL1 + 4,
                               dpp::ROW_SHR1 + 2};
  for (unsigned width : {32u, 64u}) {
    Fixture fx(IsaFamily::Rdna4, kSgprsPerWave, 1, 8, width);
    ASSERT_NE(fx.wf, nullptr);
    fx.wf->set_exec(~uint64_t{0});
    const uint32_t reg = fx.vgpr_base() + 1;
    for (uint32_t lane = 0; lane < width; ++lane) {
      fx.cu->write_vgpr(reg, lane, 0xa5000000u + lane);
    }
    rdna4::Operand source(32, rdna4::OperandType::OPR_VGPR, 1);
    RegisterAccess regs(*fx.wf);
    for (uint32_t control : controls) {
      for (bool bound : {false, true}) {
        // Generated bodies request every active lane; observers may request fewer.
        for (uint64_t destinations : {fx.wf->exec(), uint64_t{0x9d86b4f0ac375e61}}) {
          SCOPED_TRACE(testing::Message()
                       << "width=" << width << " control=" << control << " bound=" << bound
                       << " destinations=" << destinations);
          const auto plan =
              dpp::make_dpp_plan(width, control, 10, 15, bound, 0, fx.wf->exec(), false);
          uint64_t expected_reads = 0;
          fx.plugin->reads.clear();
          std::optional<StagedOperand> staged;
          dpp::apply_dpp(source, plan, destinations, staged, *fx.wf);
          ASSERT_TRUE(staged.has_value());
          for (unsigned lane = 0; lane < width; ++lane) {
            const uint64_t lane_bit = uint64_t{1} << lane;
            if (!(destinations & lane_bit)) {
              continue;
            }
            if (plan.physical_read_dest_mask & lane_bit) {
              EXPECT_EQ(regs.read_lane(*staged, lane), 0xa5000000u + plan.source_lanes[lane])
                  << "lane=" << lane;
              expected_reads |= uint64_t{1} << plan.source_lanes[lane];
            } else if (plan.zero_source_mask & lane_bit) {
              EXPECT_EQ(regs.read_lane(*staged, lane), 0u) << "lane=" << lane;
            }
          }
          ASSERT_EQ(fx.plugin->reads.size(), 1u);
          EXPECT_EQ(fx.plugin->reads.front().physical_reg, reg);
          EXPECT_EQ(fx.plugin->reads.front().lane_mask, expected_reads);
          EXPECT_EQ(fx.plugin->reads.front().byte_mask, ExecutionPlugin::kFullByteMask);
        }
      }
    }
  }
}

TEST(RegisterAccessTest, Packed16DppObservesSelectedPhysicalLanesAndHalves) {
  Fixture fx(rocjitsu::IsaFamily::Rdna4, kSgprsPerWave, 1, 8);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_exec(0b0101);
  const uint32_t base = fx.vgpr_base();
  for (uint32_t lane = 0; lane < 4; ++lane) {
    fx.cu->write_vgpr(base + 1, lane, ((0xc000u + lane) << 16) | 0x1234u);
  }
  rdna4::Operand source(16, rdna4::OperandType::OPR_VGPR, 129, true);
  RegisterAccess regs(*fx.wf);
  std::optional<StagedOperand> staged;
  // Swap adjacent lanes: active destinations 0 and 2 read inactive sources 1 and 3.
  const auto plan =
      dpp::make_dpp_plan(fx.wf->wf_size(), 0xb1, 0xf, 0xf, false, true, fx.wf->exec(), true);
  dpp::apply_dpp(source, plan, fx.wf->exec(), staged, *fx.wf);
  ASSERT_TRUE(staged.has_value());
  EXPECT_EQ(regs.read_lane(*staged, 0), 0xc001u);
  EXPECT_EQ(regs.read_lane(*staged, 2), 0xc003u);
  ASSERT_EQ(fx.plugin->reads.size(), 2u);
  for (size_t i = 0; i < 2; ++i) {
    EXPECT_EQ(fx.plugin->reads[i].physical_reg, base + 1);
    EXPECT_EQ(fx.plugin->reads[i].lane_mask, uint64_t{1} << (2 * i + 1));
    EXPECT_EQ(fx.plugin->reads[i].byte_mask, ExecutionPlugin::kHighHalfByteMask);
  }
  staged.reset();
  fx.plugin->reads.clear();
  dpp::apply_source_modifiers(source, staged, *fx.wf, 0x8000, {.absolute = 1}, 0);
  ASSERT_TRUE(staged.has_value());
  EXPECT_EQ(regs.read_lane(*staged, 0), 0x4000u);
  EXPECT_EQ(regs.read_lane(*staged, 2), 0x4002u);
  ASSERT_EQ(fx.plugin->reads.size(), 2u);
  for (size_t i = 0; i < 2; ++i) {
    EXPECT_EQ(fx.plugin->reads[i].physical_reg, base + 1);
    EXPECT_EQ(fx.plugin->reads[i].lane_mask, uint64_t{1} << (2 * i));
    EXPECT_EQ(fx.plugin->reads[i].byte_mask, ExecutionPlugin::kHighHalfByteMask);
  }
  fx.plugin->reads.clear();
  fx.plugin->writes.clear();
  rdna4::Operand outside_src(16, rdna4::OperandType::OPR_VGPR, 128 + 8, true);
  rdna4::Operand outside_dst(16, rdna4::OperandType::OPR_VGPR, 128 + 8, false, true);
  EXPECT_EQ(regs.read_lane(outside_src, 0), 0u);
  regs.write_lane(outside_dst, 0, 0xbeefu);
  EXPECT_TRUE(fx.plugin->reads.empty());
  EXPECT_TRUE(fx.plugin->writes.empty());
}

TEST(RegisterAccessTest, Packed16DppObservesBroadcastSourcesOnceAndSkipsSuppressedReads) {
  Fixture fx(rocjitsu::IsaFamily::Rdna4, kSgprsPerWave, 1, 8);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_exec(0xf);
  const uint32_t reg = fx.vgpr_base() + 1;
  fx.cu->write_vgpr(reg, 3, 0xc2001234);
  rdna4::Operand source(16, rdna4::OperandType::OPR_VGPR, 129, true);
  RegisterAccess regs(*fx.wf);
  std::optional<StagedOperand> staged;
  // All four destinations broadcast lane 3.
  const auto broadcast =
      dpp::make_dpp_plan(fx.wf->wf_size(), 0xff, 0xf, 0xf, false, true, fx.wf->exec(), true);
  dpp::apply_dpp(source, broadcast, fx.wf->exec(), staged, *fx.wf);
  ASSERT_TRUE(staged.has_value());
  for (uint32_t lane = 0; lane < 4; ++lane) {
    EXPECT_EQ(regs.read_lane(*staged, lane), 0xc200u);
  }
  ASSERT_EQ(fx.plugin->reads.size(), 1u);
  EXPECT_EQ(fx.plugin->reads[0].physical_reg, reg);
  EXPECT_EQ(fx.plugin->reads[0].lane_mask, 1u << 3);
  EXPECT_EQ(fx.plugin->reads[0].byte_mask, ExecutionPlugin::kHighHalfByteMask);

  fx.wf->set_exec(1);
  for (bool bound : {false, true}) {
    fx.plugin->reads.clear();
    const auto missing = dpp::make_dpp_plan(fx.wf->wf_size(), dpp::ROW_SHR1, 0xf, 0xf, bound, true,
                                            fx.wf->exec(), true);
    dpp::apply_dpp(source, missing, fx.wf->exec(), staged, *fx.wf);
    EXPECT_TRUE(fx.plugin->reads.empty());
    EXPECT_EQ(regs.read_lane(*staged, 0), 0u);
  }
  for (uint32_t fi : {0u, 1u}) {
    fx.plugin->reads.clear();
    // DPP8 broadcasts inactive lane 3. FI controls whether it is read.
    dpp::apply_dpp8(source, 3, fi, staged, *fx.wf);
    EXPECT_EQ(regs.read_lane(*staged, 0), fi ? 0xc200u : 0u);
    ASSERT_EQ(fx.plugin->reads.size(), fi);
    if (fi) {
      EXPECT_EQ(fx.plugin->reads[0].physical_reg, reg);
      EXPECT_EQ(fx.plugin->reads[0].lane_mask, 1u << 3);
      EXPECT_EQ(fx.plugin->reads[0].byte_mask, ExecutionPlugin::kHighHalfByteMask);
    }
  }
}

TEST(RegisterAccessTest, WholeVgprRequiresTheOriginalSelectorAndWidth) {
  ScopedIsaExecutionBackend scope(&cdna5::execution_backend());
  using Type = cdna5::OperandType;
  cdna5::Operand delegate(32, Type::OPR_VGPR, 2);
  for (int index : {0, 127, 128, 255}) {
    for (bool biased : {false, true}) {
      const int selector = index + (biased ? 256 : 0);
      cdna5::Operand operand(64, biased ? Type::OPR_SRC : Type::OPR_VGPR, selector);
      ASSERT_EQ(operand.decoded_whole_vgpr(), index);
      auto word = operand;
      word.size_bits_ = 32;
      EXPECT_FALSE(word.decoded_whole_vgpr());
      for (int changed : {selector ^ 256, selector + 512, selector - 512}) {
        operand.encoding_value_ = changed;
        EXPECT_FALSE(operand.decoded_whole_vgpr());
      }
      operand.encoding_value_ = selector;
      {
        ScopedOperandDelegate redirect(operand, &delegate);
        EXPECT_FALSE(operand.decoded_whole_vgpr());
      }
      EXPECT_EQ(operand.decoded_whole_vgpr(), index);
    }
  }
}

TEST(RegisterAccessTest, WholeSourceUsesItsOwnBankInTheCurrentMode) {
  Fixture fx(IsaFamily::Cdna5, kSgprsPerWave, 1, 1024);
  ASSERT_NE(fx.wf, nullptr);
  RegisterAccess regs(*fx.wf);
  const auto roles = {VgprMsbRole::None, VgprMsbRole::Src0, VgprMsbRole::Src1, VgprMsbRole::Src2,
                      VgprMsbRole::Dst};
  for (unsigned bank = 0; bank < 4; ++bank) {
    fx.cu->write_vgpr(fx.vgpr_base() + 256 * bank + 255, 2, 42 + bank);
  }
  cdna5::Operand src(32, cdna5::OperandType::OPR_SRC, 511);
  fx.wf->set_vgpr_msb_mode(0x39);
  EXPECT_EQ(regs.try_read_ordinary_vgpr(src), nullptr);
  fx.cu->set_plugin_group(nullptr);
  for (auto mode : {0x39, 0xe4, 0x00}) {
    fx.wf->set_vgpr_msb_mode(mode);
    for (auto role : roles) {
      src.set_vgpr_msb_role(role);
      const auto *data = regs.try_read_ordinary_vgpr(src);
      ASSERT_NE(data, nullptr);
      EXPECT_EQ(data[2], 42 + fx.wf->vgpr_msb_for_role(role));
    }
  }
  fx.wf->set_vgpr_msb_mode(0x39);
  src.encoding_value_ = 510;
  EXPECT_EQ(regs.try_read_ordinary_vgpr(src), nullptr);
  ScopedIsaExecutionBackend other(&cdna4::execution_backend());
  cdna4::Operand legacy(32, cdna4::OperandType::OPR_SRC, 511);
  legacy.set_vgpr_msb_role(VgprMsbRole::Src0);
  ASSERT_EQ(legacy.decoded_whole_vgpr(), 255u);
  EXPECT_EQ(regs.try_read_ordinary_vgpr(legacy), nullptr);
}

TEST(RegisterAccessTest, BankedCustomOperandsKeepTheirStorageCallbacks) {
  Fixture fx(IsaFamily::Cdna5, kSgprsPerWave, 1, 512, 32, 272);
  ASSERT_NE(fx.wf, nullptr);
  class Source final : public IsaOperand<cdna5::Isa> {
  public:
    explicit Source(Fixture &fixture)
        : IsaOperand<cdna5::Isa>(32, cdna5::OperandType::OPR_SRC, 259), fixture_(fixture) {
      is_vgpr_ = true;
      initialize_vgpr_reference(3);
      set_vgpr_msb_role(VgprMsbRole::Src0);
    }
    bool execution_backend_available() const override { return true; }
    std::optional<uint32_t> vgpr_base_impl(const Wavefront &wf) const override {
      fixture_.cu->set_plugin_group(fixture_.plugin_group);
      return wf.vgpr_alloc().base + 3 + (wf.vgpr_msb_for_role(vgpr_msb_role()) << 8);
    }

  private:
    Fixture &fixture_;
  } source(fx);
  fx.wf->set_vgpr_msb_mode(1);
  fx.wf->set_exec(1);
  fx.cu->write_vgpr(fx.vgpr_base() + 259, 0, 42);
  fx.cu->set_plugin_group(nullptr);
  RegisterAccess registers(*fx.wf);
  ASSERT_EQ(source.decoded_whole_vgpr(), 3u);
  EXPECT_FALSE(registers.try_bulk_write_operand(source, 1, [](uint32_t *const *, uint64_t) {
    ADD_FAILURE() << "The operand supplies no mutable base";
    return 0;
  }));
  fx.plugin->reads.clear();
  arith::VectorInput32 input(registers, *fx.wf, source, 1);
  EXPECT_EQ(input.data[0], 42u);
  ASSERT_EQ(fx.plugin->reads.size(), 1u);
  EXPECT_EQ(fx.plugin->reads.front().physical_reg, fx.vgpr_base() + 259);
  EXPECT_EQ(fx.plugin->reads.front().lane_mask, 1u);
}

TEST(RegisterAccessTest, BankedStorageRequiresAnExecutableReceiverAfterAssignment) {
  Fixture fx(IsaFamily::Cdna5, kSgprsPerWave, 1, 512, 32, 272);
  ASSERT_NE(fx.wf, nullptr);
  fx.cu->set_plugin_group(nullptr);
  fx.wf->set_vgpr_msb_mode(1 << 6);
  const cdna5::Operand full(32, cdna5::OperandType::OPR_VGPR, 3);
  auto dst = [] {
    ScopedIsaExecutionBackend model(nullptr);
    return cdna5::Operand(32, cdna5::OperandType::OPR_VGPR, 3);
  }();
  static_cast<Operand &>(dst) = full;
  dst.set_vgpr_msb_role(VgprMsbRole::Dst);
  ASSERT_FALSE(dst.execution_backend_available());
  RegisterAccess registers(*fx.wf);
  EXPECT_EQ(registers.try_read_ordinary_vgpr(dst), nullptr);
  EXPECT_FALSE(registers.try_bulk_write_operand(dst, 1, [](uint32_t *const *, uint64_t) {
    ADD_FAILURE() << "A model-only operand supplies no banked storage";
    return 0;
  }));
}

TEST(RegisterAccessTest, BankedWordOutsideTheAllocationRetainsLogicalRouting) {
  Fixture fx(IsaFamily::Cdna5, kSgprsPerWave, 1, 512, 32, 272);
  ASSERT_NE(fx.wf, nullptr);
  fx.cu->set_plugin_group(nullptr);
  RegisterAccess regs(*fx.wf);
  fx.wf->set_vgpr_msb_mode(1);
  for (int index : {15, 16}) {
    cdna5::Operand src(32, cdna5::OperandType::OPR_SRC, index + 256);
    src.set_vgpr_msb_role(VgprMsbRole::Src0);
    EXPECT_EQ(regs.try_read_ordinary_vgpr(src) != nullptr, index == 15);
  }
}

TEST(RegisterAccessTest, BankedBulkWritesRequireTheWholeTupleAndPreserveLaneMasks) {
  Fixture fx(IsaFamily::Cdna5, kSgprsPerWave, 1, 512);
  ASSERT_NE(fx.wf, nullptr);
  fx.cu->set_plugin_group(nullptr);
  fx.wf->set_vgpr_msb_mode(1 << 6);
  fx.wf->set_vgpr_write_mask(2);
  RegisterAccess regs(*fx.wf);
  auto check = [&]<unsigned Words>() {
    cdna5::Operand dst(32 * Words, cdna5::OperandType::OPR_VGPR, 256 - Words);
    dst.set_vgpr_msb_role(VgprMsbRole::Dst);
    const auto end = fx.vgpr_base() + 512;
    for (unsigned i = 0; i < Words; ++i) {
      fx.cu->write_vgpr(end - Words + i, 0, 0xfeed);
    }
    const auto write = [](uint32_t *const *data, uint64_t mask) {
      EXPECT_EQ(mask, 2u);
      for (unsigned i = 0; i < Words; ++i) {
        data[i][1] = 42 + i;
      }
      return 0;
    };
    ASSERT_EQ(regs.try_bulk_write_operand<Words>(dst, 3, write), 0);
    for (unsigned i = 0; i < Words; ++i) {
      EXPECT_EQ(fx.cu->read_vgpr(end - Words + i, 1), 42 + i);
      EXPECT_EQ(fx.cu->read_vgpr(end - Words + i, 0), 0xfeedu);
    }
    cdna5::Operand outside(32 * Words, cdna5::OperandType::OPR_VGPR, 257 - Words);
    outside.set_vgpr_msb_role(VgprMsbRole::Dst);
    EXPECT_FALSE(regs.try_bulk_write_operand<Words>(outside, 3, [](uint32_t *const *, uint64_t) {
      ADD_FAILURE() << "Unexpected write across the VGPR allocation boundary";
      return 0;
    }));
  };
  check.operator()<2>();
  check.operator()<4>();
}

TEST(RegisterAccessTest, DecodedBulkDestinationFollowsWriteMaskSelectorAndBank) {
  Fixture fx(IsaFamily::Cdna5, kSgprsPerWave, 1, 512);
  ASSERT_NE(fx.wf, nullptr);
  RegisterAccess regs(*fx.wf);
  cdna5::Operand dst(32, cdna5::OperandType::OPR_VGPR, 3);
  dst.set_vgpr_msb_role(VgprMsbRole::Dst);
  ASSERT_EQ(dst.decoded_whole_vgpr(), 3u);
  auto write = [](uint32_t *const *data, uint64_t mask) {
    EXPECT_EQ(mask, 2u);
    data[0][1] = 42;
    return 0;
  };
  fx.wf->set_vgpr_write_mask(2);
  EXPECT_FALSE(regs.try_bulk_write_operand(dst, 3, write));
  fx.cu->set_plugin_group(nullptr);
  ASSERT_EQ(regs.try_bulk_write_operand(dst, 3, write), 0);
  EXPECT_EQ(fx.cu->read_vgpr(fx.vgpr_base() + 3, 1), 42u);
  fx.wf->set_vgpr_msb_mode(1 << 6);
  ASSERT_EQ(regs.try_bulk_write_operand(dst, 3, write), 0);
  EXPECT_EQ(fx.cu->read_vgpr(fx.vgpr_base() + 259, 1), 42u);

  fx.wf->set_vgpr_msb_mode(0);
  cdna5::Operand tuple(64, cdna5::OperandType::OPR_VGPR, 3);
  tuple.size_bits_ = 32;
  ++tuple.encoding_value_;
  EXPECT_FALSE(tuple.decoded_whole_vgpr());
  ASSERT_EQ(regs.try_bulk_write_operand(tuple, 3, write), 0);
  EXPECT_EQ(fx.cu->read_vgpr(fx.vgpr_base() + 4, 1), 42u);
}

TEST(RegisterAccessTest, Packed16PhysicalMappingIncludesSourceAndDestinationMsb) {
  Fixture fx(rocjitsu::IsaFamily::Cdna5, kSgprsPerWave, 1, 1024);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_exec(1);
  fx.wf->set_vgpr_msb_mode(1 | (2 << 2) | (3 << 6));
  const uint32_t base = fx.vgpr_base();
  RegisterAccess regs(*fx.wf);
  for (auto role : {VgprMsbRole::Src0, VgprMsbRole::Src1}) {
    const uint32_t reg = base + (fx.wf->vgpr_msb_for_role(role) << 8) + 1;
    fx.cu->write_vgpr(reg, 0, 0xc2001234);
    cdna5::Operand source(16, cdna5::OperandType::OPR_VGPR, 129, true);
    source.set_vgpr_msb_role(role);
    EXPECT_EQ(regs.read_lane(source, 0), 0xc200u);
    ASSERT_EQ(fx.plugin->reads.back().physical_reg, reg);
    EXPECT_EQ(fx.plugin->reads.back().byte_mask, ExecutionPlugin::kHighHalfByteMask);
  }
  const uint32_t dst_reg = base + (3u << 8) + 1;
  fx.cu->write_vgpr(dst_reg, 0, 0xc2001234);
  cdna5::Operand dst(16, cdna5::OperandType::OPR_VGPR, 129, false, true);
  dst.set_vgpr_msb_role(VgprMsbRole::Dst);
  regs.write_lane(dst, 0, 0x4000);
  EXPECT_EQ(fx.cu->read_vgpr(dst_reg, 0), 0x40001234u);
  ASSERT_EQ(fx.plugin->writes.size(), 1u);
  EXPECT_EQ(fx.plugin->writes[0].physical_reg, dst_reg);
  EXPECT_EQ(fx.plugin->writes[0].byte_mask, ExecutionPlugin::kHighHalfByteMask);
}

TEST(RegisterAccessTest, OperandWritePair32ViewObservesBothPhysicalRegisters) {
  {
    Fixture fx;
    ASSERT_NE(fx.wf, nullptr);
    constexpr uint32_t logical_vgpr = 16;
    constexpr uint32_t lane_base = 4;
    constexpr uint64_t lane_mask = 0b1011u << lane_base;
    const uint32_t base = fx.vgpr_base();

    cdna4::Operand dst(64, cdna4::OperandType::OPR_VGPR, logical_vgpr);
    RegisterAccess regs(*fx.wf);
    auto view = regs.write_operand_pair32(dst, lane_mask);
    ASSERT_TRUE(
        (publish_wide(view, lane_base, 0x1122334455667788ull, /*lane_mask=*/0b1011)).succeeded());

    ASSERT_EQ(fx.plugin->writes.size(), 2u);
    EXPECT_EQ(fx.plugin->writes[0].physical_reg, base + logical_vgpr);
    EXPECT_EQ(fx.plugin->writes[1].physical_reg, base + logical_vgpr + 1);
    for (const WriteEvent &event : fx.plugin->writes) {
      EXPECT_EQ(event.lane_mask, lane_mask);
      EXPECT_EQ(event.byte_mask, ExecutionPlugin::kFullByteMask);
    }
    EXPECT_EQ(fx.cu->read_vgpr(base + logical_vgpr, lane_base), 0x55667788u);
    EXPECT_EQ(fx.cu->read_vgpr(base + logical_vgpr + 1, lane_base), 0x11223344u);
  }
}

TEST(RegisterAccessTest, PrivateStoragePartialAliasKeepsLaneOrder) {
  uint32_t words[64];
  for (int i = 0; i < 64; ++i) {
    words[i] = i + 1;
  }
  amdgpu::VgprStorage storage(words, 64, false, rj_internal_cpu_init_flags(nullptr));
  storage.store_chunk(1, 63, words, (uint64_t{1} << 62) - 1);
  for (int i = 0; i < 63; ++i) {
    EXPECT_EQ(words[i], 1U);
  }
  EXPECT_EQ(words[63], 64U);
}

// Shared VGPR halves mirror whole words, including bytes preserved by a partial write.
TEST(RegisterAccessTest, SharedStorageWindowMatchesOrderedLaneWrites) {
  const uint64_t cpu = rj_internal_cpu_init_flags(nullptr);
  for (uint32_t lane_base : {0U, 7U, 31U, 32U, 47U}) {
    for (uint32_t count : {1U, 3U, 17U, 64U - lane_base}) {
      if (count > 64 - lane_base) {
        continue;
      }
      for (uint32_t bits : {UINT32_MAX, 0x00ff00ffU}) {
        for (uint64_t mask : {UINT64_MAX, uint64_t{0x5555555555555555},
                              uint64_t{0x0000000500000003}, uint64_t{2}}) {
          for (bool alias : {false, true}) {
            uint32_t actual[64], expected[64], source[64];
            for (int i = 0; i < 64; ++i) {
              actual[i] = expected[i] = 0x1020304U * (i + 1);
              source[i] = ~actual[i];
            }
            amdgpu::VgprStorage storage(actual, 64, true, cpu);
            const uint32_t *input = alias ? actual : source;
            const uint32_t *reference = alias ? expected : source;
            for (uint32_t i = 0; i < count; ++i) {
              if ((mask >> i) & 1) {
                const uint32_t lane = lane_base + i;
                const uint32_t value = (expected[lane] & ~bits) | (reference[i] & bits);
                expected[lane] = expected[lane ^ 32] = value;
              }
            }
            storage.store_chunk(lane_base, count, input, mask, bits);
            EXPECT_TRUE(std::equal(actual, actual + 64, expected))
                << "base=" << lane_base << " count=" << count << " bits=" << bits
                << " mask=" << mask << " alias=" << alias;
          }
        }
      }
    }
  }
}

TEST(RegisterAccessTest, OperandWriteViewRejectsStoreWindowPastWaveEnd) {
  {
    Fixture fx;
    ASSERT_NE(fx.wf, nullptr);
    cdna4::Operand dst(32, cdna4::OperandType::OPR_VGPR, 20);
    RegisterAccess regs(*fx.wf);
    auto view = regs.write_operand(dst, ~uint64_t{0});

    fx.wf->clear_instruction_execution_error();
    EXPECT_TRUE((publish_words(view, /*lane_base=*/63, 0x1234u, /*lane_mask=*/1)).failed());
    EXPECT_EQ(fx.wf->instruction_execution_error(),
              InstructionExecutionError::InvalidRegisterAccess);
  }
}

TEST(RegisterAccessTest, OperandWriteViewsObserveActiveLanes) {
  {
    Fixture fx;
    ASSERT_NE(fx.wf, nullptr);
    uint32_t base = fx.vgpr_base();
    constexpr uint32_t logical_vgpr = 17;
    cdna4::Operand dst(32, cdna4::OperandType::OPR_VGPR, logical_vgpr);

    RegisterAccess regs(*fx.wf);
    auto view = regs.write_operand(dst, /*lane_mask=*/0b1011u << 4);
    EXPECT_TRUE((publish_words(view, /*lane_base=*/4, 0xABCDu, /*lane_mask=*/0b1011)).succeeded());

    ASSERT_EQ(fx.plugin->writes.size(), 1u);
    EXPECT_EQ(fx.plugin->writes[0].physical_reg, base + logical_vgpr);
    EXPECT_EQ(fx.plugin->writes[0].lane_mask, 0b1011u << 4);
    EXPECT_EQ(fx.cu->read_vgpr(base + logical_vgpr, 4), 0xABCDu);
    EXPECT_EQ(fx.cu->read_vgpr(base + logical_vgpr, 5), 0xABCDu);
    EXPECT_EQ(fx.cu->read_vgpr(base + logical_vgpr, 6), 0u);
    EXPECT_EQ(fx.cu->read_vgpr(base + logical_vgpr, 7), 0xABCDu);
  }
}

TEST(RegisterAccessTest, OperandWriteViewStoresOnlySelectedBytes) {
  {
    Fixture fx;
    ASSERT_NE(fx.wf, nullptr);
    constexpr uint32_t logical_vgpr = 18;
    constexpr uint32_t lane_base = 4;
    uint32_t reg = fx.vgpr_base() + logical_vgpr;
    fx.cu->write_vgpr(reg, lane_base, 0xAABBCCDDu);

    cdna4::Operand dst(32, cdna4::OperandType::OPR_VGPR, logical_vgpr);
    RegisterAccess regs(*fx.wf);
    auto view = regs.write_operand(dst, /*lane_mask=*/1u << lane_base,
                                   /*byte_mask=*/0b0010);
    EXPECT_TRUE((publish_words(view, lane_base, 0x11223344u, /*lane_mask=*/1)).succeeded());

    EXPECT_TRUE(fx.plugin->reads.empty());
    ASSERT_EQ(fx.plugin->writes.size(), 1u);
    EXPECT_EQ(fx.plugin->writes[0].lane_mask, 1u << lane_base);
    EXPECT_EQ(fx.plugin->writes[0].byte_mask, 0b0010);
    EXPECT_EQ(fx.cu->read_vgpr(reg, lane_base), 0xAABB33DDu);
  }
}

TEST(RegisterAccessTest, OperandWriteViewsRejectUnobservedLanes) {
  {
    Fixture fx;
    ASSERT_NE(fx.wf, nullptr);
    uint32_t base = fx.vgpr_base();
    constexpr uint64_t observed_lane_mask = 1u << 4;
    constexpr uint32_t lane_base = 4;
    constexpr uint64_t unobserved_chunk_mask = 0b10;
    RegisterAccess regs(*fx.wf);

    cdna4::Operand dst32(32, cdna4::OperandType::OPR_VGPR, 18);
    auto write32 = regs.write_operand(dst32, observed_lane_mask);
    fx.wf->clear_instruction_execution_error();
    EXPECT_TRUE((publish_words(write32, lane_base, 0x1111u, unobserved_chunk_mask)).failed());
    EXPECT_EQ(fx.wf->instruction_execution_error(),
              InstructionExecutionError::InvalidRegisterAccess);

    cdna4::Operand dst64(64, cdna4::OperandType::OPR_VGPR, 20);
    auto write64 = regs.write_operand_pair32(dst64, observed_lane_mask);
    fx.wf->clear_instruction_execution_error();
    EXPECT_TRUE((publish_wide(write64, lane_base, 0x2222u, unobserved_chunk_mask)).failed());
    EXPECT_EQ(fx.wf->instruction_execution_error(),
              InstructionExecutionError::InvalidRegisterAccess);

    cdna4::Operand dst_pair32(64, cdna4::OperandType::OPR_VGPR, 22);
    auto write_pair32 = regs.write_operand_pair32(dst_pair32, observed_lane_mask);
    fx.wf->clear_instruction_execution_error();
    EXPECT_TRUE(
        (publish_pair_words(write_pair32, lane_base, 0x3333u, 0x4444u, unobserved_chunk_mask))
            .failed());
    EXPECT_EQ(fx.wf->instruction_execution_error(),
              InstructionExecutionError::InvalidRegisterAccess);

    for (uint32_t reg : {18u, 20u, 21u, 22u, 23u}) {
      EXPECT_EQ(fx.cu->read_vgpr(base + reg, lane_base + 1), 0u);
    }
    EXPECT_EQ(fx.plugin->writes.size(), 5u);
  }
}

TEST(RegisterAccessTest, OperandReadViewFallbackUsesLaneSemantics) {
  Fixture fx(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(fx.wf, nullptr);

  rdna4::Operand inline_one(16, rdna4::OperandType::OPR_SRC, 242);
  RegisterAccess regs(*fx.wf);
  auto view = regs.read_operand(inline_one, /*lane_mask=*/0x3);

  EXPECT_FALSE(view.has_storage());
  EXPECT_TRUE(fx.plugin->reads.empty());
  EXPECT_EQ(view.lane(0), 0x3C00u);
  std::array<uint32_t, 2> broadcast;
  view.copy_to(broadcast.data(), 0, broadcast.size());
  EXPECT_EQ(broadcast[0], 0x3C00u);
  EXPECT_EQ(broadcast[1], 0x3C00u);
}

TEST(RegisterAccessTest, OperandReadViewsMaskUnobservedBytes) {
  {
    Fixture fx;
    ASSERT_NE(fx.wf, nullptr);
    constexpr uint32_t logical_vgpr = 21;
    uint32_t reg = fx.vgpr_base() + logical_vgpr;
    fx.cu->write_vgpr(reg, 0, 0xAABBCCDDu);
    fx.cu->write_vgpr(reg + 1, 0, 0x11223344u);

    cdna4::Operand src32(32, cdna4::OperandType::OPR_SRC_VGPR, 256 + logical_vgpr);
    cdna4::Operand src64(64, cdna4::OperandType::OPR_SRC_VGPR, 256 + logical_vgpr);
    RegisterAccess regs(*fx.wf);

    auto read32 = regs.read_operand(src32, /*lane_mask=*/1, /*byte_mask=*/0b0010);
    EXPECT_EQ(read32.lane(0), 0x0000CC00u);
    std::array<uint32_t, 8> low, high;
    read32.copy_to(low.data(), 0, low.size());
    EXPECT_EQ(low[0], 0x0000CC00u);

    auto read64 = regs.read_operand64(src64, /*lane_mask=*/1, /*byte_mask=*/0b0011);
    read64.copy_words_to(low.data(), high.data(), 0, low.size());
    EXPECT_EQ(low[0], 0x0000CCDDu);
    EXPECT_EQ(high[0], 0x00003344u);
  }
}

TEST(RegisterAccessTest, PartialByteRawRegionOperationsRejectBeforeSideEffects) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  auto region = RegisterAccess(*fx.wf).read_vgpr_region(fx.vgpr_base(), 1, 1, 0b0011);
  const auto reads = fx.plugin->reads.size();
  std::array<uint32_t, 64> words;
  words.fill(0xAABBCCDDu);
  const auto original_words = words;
  std::array<uint8_t, 64 * sizeof(uint32_t)> bytes;
  bytes.fill(0xA5);
  const auto original_bytes = bytes;
  auto expect_failure = [&](auto operation) {
    fx.wf->clear_instruction_execution_error();
    EXPECT_TRUE(operation().failed());
    EXPECT_EQ(fx.wf->instruction_execution_error(),
              InstructionExecutionError::InvalidRegisterAccess);
    EXPECT_EQ(fx.plugin->reads.size(), reads);
    EXPECT_TRUE(fx.plugin->writes.empty());
    EXPECT_EQ(words, original_words);
    EXPECT_EQ(bytes, original_bytes);
  };
  expect_failure([&] { return region.lanes(); });
  bool visited = false;
  expect_failure([&] { return region.for_each([&](auto) { visited = true; }); });
  EXPECT_FALSE(visited);
  expect_failure([&] { return region.copy_to(std::span(words).first(fx.wf->wf_size())); });
  expect_failure([&] { return region.copy_dwords_lane_major(bytes, 1); });
  expect_failure([&] { return region.copy_byte_to(0, 2, words); });
  expect_failure([&] { return region.copy_byte_to(0, 4, words); });
}

TEST(RegisterAccessTest, CopyByteToExtractsObservedByteAndRejectsUndersizedDestination) {
  Fixture fx(rocjitsu::IsaFamily::Cdna4, kSgprsPerWave, /*wavefront_slots=*/1, kVgprsPerWave,
             /*wave_size=*/64);
  ASSERT_NE(fx.wf, nullptr);
  ASSERT_EQ(fx.wf->wf_size(), 64u);
  for (uint32_t lane = 0; lane < 64u; ++lane) {
    fx.cu->write_vgpr(fx.vgpr_base(), lane,
                      ((0xC0u + lane) << 24) | ((0x80u + lane) << 16) | ((0x40u + lane) << 8) |
                          lane);
  }
  for (uint32_t byte = 0; byte < 4u; ++byte) {
    fx.plugin->reads.clear();
    auto region = RegisterAccess(*fx.wf).read_vgpr_region(fx.vgpr_base(), /*reg_count=*/1,
                                                          /*lane_mask=*/~uint64_t{0},
                                                          static_cast<uint8_t>(1u << byte));
    ASSERT_TRUE(region.valid());
    EXPECT_EQ(fx.plugin->reads.size(), 1u);
    std::array<uint32_t, 64> extracted{};
    EXPECT_TRUE(region.copy_byte_to(0, byte, extracted).succeeded());
    for (uint32_t lane = 0; lane < 64u; ++lane) {
      EXPECT_EQ(extracted[lane], (byte * 0x40u + lane) & 0xffu);
    }
    std::array<uint32_t, 32> too_small;
    too_small.fill(0xDEADBEEFu);
    fx.wf->clear_instruction_execution_error();
    EXPECT_TRUE(region.copy_byte_to(0, byte, too_small).failed());
    EXPECT_EQ(fx.wf->instruction_execution_error(),
              InstructionExecutionError::InvalidRegisterAccess);
    EXPECT_EQ(too_small[0], 0xDEADBEEFu);
  }
}

TEST(RegisterAccessTest, OversizedRawRegionCopyRejectsBeforeSideEffects) {
  Fixture fx(rocjitsu::IsaFamily::Cdna4, kSgprsPerWave, /*wavefront_slots=*/1, kVgprsPerWave,
             /*wave_size=*/64);
  ASSERT_NE(fx.wf, nullptr);
  ASSERT_EQ(fx.wf->wf_size(), 64u);
  for (uint32_t lane = 0; lane < fx.wf->wf_size(); ++lane) {
    fx.cu->write_vgpr(fx.vgpr_base(), lane, 0x12340000u + lane);
  }
  auto region = RegisterAccess(*fx.wf).read_vgpr_region(
      fx.vgpr_base(), /*reg_count=*/1, /*lane_mask=*/~uint64_t{0}, ExecutionPlugin::kFullByteMask);
  ASSERT_TRUE(region.valid());
  std::array<uint32_t, 65> words;
  words.fill(0xAABBCCDDu);
  const auto original_words = words;

  fx.wf->clear_instruction_execution_error();
  ASSERT_EQ(fx.wf->instruction_execution_error(), InstructionExecutionError::None);
  ASSERT_EQ(fx.wf->instruction_execution_error_detail(), nullptr);
  EXPECT_TRUE(region.copy_to(words).failed());
  EXPECT_EQ(fx.wf->instruction_execution_error(), InstructionExecutionError::InvalidRegisterAccess);
  EXPECT_STREQ(fx.wf->instruction_execution_error_detail(), "destination exceeds read region");
  EXPECT_EQ(words, original_words);
}

TEST(RegisterAccessTest, TypedScalarAccessPreservesObservationAndReadDelegates) {
  Fixture fx(rocjitsu::IsaFamily::Cdna4, kSgprsPerWave, 1, /*vgprs_per_wave=*/4);
  ASSERT_NE(fx.wf, nullptr);
  fx.wf->set_exec(1);
  fx.cu->write_sgpr(fx.sgpr_base(), 41);
  fx.plugin->sgpr_reads.clear();
  fx.plugin->sgpr_writes.clear();
  fx.plugin->reads.clear();
  cdna4::Operand src(32, cdna4::OperandType::OPR_SSRC, 0);
  cdna4::Operand dst(32, cdna4::OperandType::OPR_SDST, 1);
  cdna4::Operand vector(32, cdna4::OperandType::OPR_VGPR, 127);
  ASSERT_FALSE(src.is_vgpr());
  ASSERT_FALSE(dst.is_vgpr());
  RegisterAccess registers(*fx.wf);
  EXPECT_EQ(registers.read_scalar(src), 41u);
  registers.write_scalar(dst, 42);
  EXPECT_EQ(fx.cu->read_sgpr_storage(fx.sgpr_base() + 1), 42u);
  EXPECT_EQ(fx.plugin->sgpr_reads, std::vector<uint32_t>{fx.sgpr_base()});
  EXPECT_EQ(fx.plugin->sgpr_writes, std::vector<uint32_t>{fx.sgpr_base() + 1});
  {
    ScopedOperandDelegate delegate(src, &dst);
    EXPECT_EQ(registers.read_scalar(src), 42u);
  }
  const auto scalar_reads = fx.plugin->sgpr_reads.size();
  {
    // Reject unowned VGPR backing before interpreting the delegated scalar selector.
    ScopedOperandDelegate delegate(src, &vector);
    EXPECT_EQ(registers.read_scalar(src), 0u);
  }
  EXPECT_EQ(fx.plugin->sgpr_reads.size(), scalar_reads);
  EXPECT_TRUE(fx.plugin->reads.empty());
}

TEST(RegisterAccessTest, TypedScalarAccessHonorsRoundedAllocationAndSelectorKind) {
  Fixture fx(IsaFamily::Cdna4, /*requested_sgprs=*/17);
  ASSERT_NE(fx.wf, nullptr);
  RegisterAccess registers(*fx.wf);
  using Kind = cdna4::OperandType;
  fx.cu->write_sgpr(fx.sgpr_base(), 41);
  fx.cu->write_sgpr(fx.sgpr_base() + 32, 42);
  fx.plugin->sgpr_reads.clear();
  fx.plugin->sgpr_writes.clear();

  registers.write_scalar(cdna4::Operand(32, Kind::OPR_SDST, 31), 43);
  registers.write_scalar(cdna4::Operand(32, Kind::OPR_SDST, 32), 44);
  EXPECT_EQ(registers.read_scalar(cdna4::Operand(32, Kind::OPR_SSRC, 31)), 43u);
  EXPECT_EQ(registers.read_scalar(cdna4::Operand(32, Kind::OPR_SSRC, 32)), 41u);
  EXPECT_EQ(fx.cu->read_sgpr_storage(fx.sgpr_base() + 32), 42u);
  EXPECT_EQ(registers.read_scalar(cdna4::Operand(32, Kind::OPR_SIMM32, 31)), 31u);
  EXPECT_EQ(registers.read_scalar(cdna4::Operand(32, Kind::OPR_SIMM32, 192)), 192u);
  EXPECT_EQ(registers.read_scalar(cdna4::Operand(32, Kind::OPR_SSRC, 192)), 64u);
  EXPECT_EQ(fx.plugin->sgpr_reads, (std::vector<uint32_t>{fx.sgpr_base() + 31, fx.sgpr_base()}));
  EXPECT_EQ(fx.plugin->sgpr_writes, std::vector<uint32_t>{fx.sgpr_base() + 31});
}

TEST(RegisterAccessTest, TypedScalarPairChecksBothWordsAndObservesOneTuple) {
  Fixture fx(IsaFamily::Cdna4, /*requested_sgprs=*/17);
  ASSERT_NE(fx.wf, nullptr);
  RegisterAccess registers(*fx.wf);
  using Kind = cdna4::OperandType;
  constexpr uint64_t value = 0x1234567887654321ull;
  fx.cu->write_sgpr(fx.sgpr_base(), 41);
  fx.cu->write_sgpr(fx.sgpr_base() + 1, 42);
  fx.plugin->scalar_reads.clear();
  fx.plugin->scalar_writes.clear();

  cdna4::Operand src(64, Kind::OPR_SSRC, 30);
  registers.write_scalar64(cdna4::Operand(64, Kind::OPR_SDST, 30), value);
  registers.write_scalar64(cdna4::Operand(64, Kind::OPR_SDST, 31), 0);
  EXPECT_EQ(registers.read_scalar64(src), value);
  EXPECT_EQ(registers.read_scalar64(cdna4::Operand(64, Kind::OPR_SSRC, 31)), (42ull << 32) | 41);
  EXPECT_EQ(fx.plugin->scalar_reads,
            (std::vector<RegisterRef>{{RegClass::SGPR, 30, 2}, {RegClass::SGPR, 0, 2}}));
  EXPECT_EQ(fx.plugin->scalar_writes, (std::vector<RegisterRef>{{RegClass::SGPR, 30, 2}}));
}

TEST(RegisterAccessTest, TypedScalarPairRetainsVectorOwnershipChecks) {
  Fixture fx(IsaFamily::Rdna4, kSgprsPerWave, 1, /*vgprs_per_wave=*/16, /*wave_size=*/32);
  ASSERT_NE(fx.wf, nullptr);
  ASSERT_LT(fx.cu->vgpr_allocation_block_size(), 127u);
  RegisterAccess registers(*fx.wf);
  using Kind = rdna4::OperandType;
  fx.cu->write_sgpr(fx.sgpr_base(), 41);
  fx.plugin->scalar_reads.clear();
  {
    rdna4::Operand src(64, Kind::OPR_SSRC, 0);
    rdna4::Operand vector(64, Kind::OPR_VGPR, 127);
    ScopedOperandDelegate delegate(src, &vector);
    EXPECT_EQ(registers.read_scalar64(src), 0u);
  }

  // A synthetic scalar operand in the vector selector space still needs
  // the ordinary VGPR ownership check.
  rdna4::Operand unowned(64, Kind::OPR_SSRC, 256 + 127);
  EXPECT_EQ(registers.read_scalar64(unowned), 0u);
  registers.write_scalar64(unowned, 0);
  EXPECT_TRUE(fx.plugin->scalar_reads.empty());
  EXPECT_FALSE(fx.wf->instruction_execution_failed());
}

TEST(RegisterAccessTest, ScalarBackedPartialByteStoresRejectBeforeObservation) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  const uint32_t reg = fx.sgpr_base() + 4;
  fx.cu->write_sgpr(reg, 0xAABBCCDDu);
  cdna4::Operand dst(32, cdna4::OperandType::OPR_SDST, 4);
  RegisterAccess regs(*fx.wf);
  auto write = regs.write_operand(dst, 1, 0b0011);
  auto expect_failure = [&](auto operation) {
    fx.wf->clear_instruction_execution_error();
    EXPECT_TRUE(operation().failed());
    EXPECT_EQ(fx.wf->instruction_execution_error(),
              InstructionExecutionError::InvalidRegisterAccess);
    EXPECT_EQ(fx.cu->read_sgpr_storage(reg), 0xAABBCCDDu);
    EXPECT_TRUE(fx.plugin->sgpr_reads.empty());
    EXPECT_TRUE(fx.plugin->sgpr_writes.empty());
  };
  expect_failure([&] { return publish_words(write, 0, 1, 1); });
}

TEST(RegisterAccessTest, OperandStoreRejectsInvalidWindowBeforeShiftingLaneMask) {
  Fixture fx(rocjitsu::IsaFamily::Cdna4, kSgprsPerWave, /*wavefront_slots=*/1, kVgprsPerWave,
             /*wave_size=*/32);
  ASSERT_NE(fx.wf, nullptr);
  cdna4::Operand dst(32, cdna4::OperandType::OPR_VGPR, 4);
  auto write = RegisterAccess(*fx.wf).write_operand(dst, 1);
  const auto writes = fx.plugin->writes.size();
  for (uint32_t lane_base : {32u, 64u, UINT32_MAX}) {
    fx.wf->clear_instruction_execution_error();
    EXPECT_TRUE(publish_words(write, lane_base, 1, 1).failed());
    EXPECT_EQ(fx.wf->instruction_execution_error(),
              InstructionExecutionError::InvalidRegisterAccess);
    EXPECT_EQ(fx.cu->read_vgpr(fx.vgpr_base() + 4, 0), 0u);
    EXPECT_EQ(fx.plugin->writes.size(), writes);
    EXPECT_STREQ(fx.wf->instruction_execution_error_detail(),
                 "store lane window exceeds wave size");
  }
}

TEST(RegisterAccessTest, ConstPhysicalReadWriteAcquisitionRejectsBeforeObservation) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  const ComputeUnitCore &cu = *fx.cu;
  RegisterAccess regs(cu);
  auto region = regs.readwrite_vgpr_region(fx.vgpr_base(), 1, 1);
  EXPECT_FALSE(region.write().valid());
  EXPECT_EQ(fx.wf->instruction_execution_error(), InstructionExecutionError::InvalidRegisterAccess);
  EXPECT_TRUE(fx.plugin->reads.empty());
  EXPECT_TRUE(fx.plugin->writes.empty());
  region.set_linear_word(0, 1);
  EXPECT_EQ(fx.cu->read_vgpr(fx.vgpr_base(), 0), 0u);
}

TEST(RegisterAccessTest, RejectedReadRegionsReportIssuingWaveAtInstructionBoundary) {
  Fixture fx(rocjitsu::IsaFamily::Cdna4, kSgprsPerWave, /*wavefront_slots=*/2);
  ASSERT_NE(fx.wf, nullptr);
  Wavefront *neighbor = fx.cu->dispatch_wf(/*wg_id=*/1, /*pc=*/0, kSgprsPerWave, kVgprsPerWave);
  ASSERT_NE(neighbor, nullptr);
  const uint32_t destination = fx.vgpr_base() + 4;
  const uint32_t neighbor_base = neighbor->vgpr_alloc().base;
  const uint32_t issuer_last = fx.vgpr_base() + fx.cu->vgpr_allocation_block_size() - 1;
  ASSERT_EQ(issuer_last + 1, neighbor_base);
  ASSERT_TRUE(fx.cu->owns_vgpr_range(*fx.wf, issuer_last, 1));
  ASSERT_TRUE(fx.cu->owns_vgpr_range(*neighbor, neighbor_base, 1));
  ASSERT_FALSE(RegisterAccess(*fx.cu).read_vgpr_region(issuer_last, 2, 1).valid());
  fx.cu->write_vgpr(destination, 0, 0xAABBCCDDu);
  fx.cu->write_vgpr(neighbor_base, 0, 0x11223344u);

  class RejectedRead : public Instruction {
  public:
    uint32_t source_base;
    bool snapshot;
    std::array<uint8_t, 1> bytes{0xA5};
    RejectedRead(uint32_t source_base, bool snapshot)
        : Instruction("rejected_read",
                      [](Instruction &inst, void *ctx) {
                        auto &self = static_cast<RejectedRead &>(inst);
                        auto &wf = *static_cast<Wavefront *>(ctx);
                        RegisterAccess regs(wf);
                        auto region = regs.read_vgpr_region(self.source_base, self.snapshot ? 2 : 1,
                                                            1, self.snapshot ? 0xF : 0b0011);
                        if (self.snapshot) {
                          if (region.copy_dwords_lane_major(self.bytes, 1).failed()) {
                            return;
                          }
                        } else if (region.lanes().failed()) {
                          return;
                        }
                        regs.write_vgpr(wf.vgpr_alloc().base + 4, 0, 1);
                      }),
          source_base(source_base), snapshot(snapshot) {}
  };
  Instruction valid_store("valid_store", [](Instruction &, void *ctx) {
    auto &wf = *static_cast<Wavefront *>(ctx);
    RegisterAccess(wf).write_vgpr(wf.vgpr_alloc().base + 4, 0, 0x55667788u);
  });
  for (bool snapshot : {false, true}) {
    fx.cu->write_vgpr(destination, 0, 0xAABBCCDDu);
    // The snapshot range crosses the allocation boundary; neither physical
    // owner lookup can identify a single wave for it.
    const uint32_t source = snapshot ? issuer_last : neighbor_base;
    RejectedRead instruction(source, snapshot);
    std::string detail;
    EXPECT_TRUE(fx.cu->execute_instruction(&instruction, *fx.wf, &detail).failed());
    EXPECT_EQ(fx.wf->instruction_execution_error(),
              InstructionExecutionError::InvalidRegisterAccess);
    const char *expected = snapshot ? "VGPR snapshot destination is smaller than the wave region"
                                    : "partial-byte VgprReadRegion does not expose raw lane spans";
    EXPECT_STREQ(fx.wf->instruction_execution_error_detail(), expected);
    EXPECT_EQ(detail, expected);
    EXPECT_EQ(instruction.bytes[0], 0xA5);
    EXPECT_EQ(fx.cu->read_vgpr(destination, 0), 0xAABBCCDDu);
    EXPECT_EQ(fx.cu->read_vgpr(neighbor_base, 0), 0x11223344u);
    EXPECT_FALSE(neighbor->instruction_execution_failed());
    EXPECT_EQ(neighbor->instruction_execution_error_detail(), nullptr);
    EXPECT_TRUE(fx.cu->execute_instruction(&valid_store, *fx.wf).succeeded());
    EXPECT_FALSE(fx.wf->instruction_execution_failed());
    EXPECT_EQ(fx.wf->instruction_execution_error_detail(), nullptr);
    EXPECT_EQ(fx.cu->read_vgpr(destination, 0), 0x55667788u);
    EXPECT_EQ(fx.cu->read_vgpr(neighbor_base, 0), 0x11223344u);
  }
}

TEST(RegisterAccessTest, PhysicalWriteStatusAtInstructionBoundary) {
  Fixture fx(rocjitsu::IsaFamily::Cdna4, kSgprsPerWave, /*wavefront_slots=*/2);
  ASSERT_NE(fx.wf, nullptr);
  Wavefront *neighbor = fx.cu->dispatch_wf(/*wg_id=*/1, /*pc=*/0, kSgprsPerWave, kVgprsPerWave);
  ASSERT_NE(neighbor, nullptr);
  const uint32_t neighbor_sgpr = neighbor->sgpr_alloc().base;
  const uint32_t issuer_last = fx.sgpr_base() + fx.cu->sgpr_allocation_block_size() - 1;
  const uint32_t neighbor_vgpr = neighbor->vgpr_alloc().base;
  ASSERT_EQ(issuer_last + 1, neighbor_sgpr);
  fx.cu->write_sgpr(issuer_last, 0x11223344u);
  fx.cu->write_sgpr(neighbor_sgpr, 0x55667788u);
  fx.cu->write_vgpr(neighbor_vgpr, 0, 0xAABBCCDDu);

  enum class Operation { Sgpr, Sgpr64, ConstSgpr, ConstSgpr64, ConstVgpr, ConstReadWriteVgpr };
  class PhysicalWriteAttempt : public Instruction {
  public:
    PhysicalWriteAttempt(Operation operation, uint32_t sgpr, uint32_t vgpr)
        : Instruction("physical_write_attempt",
                      [](Instruction &inst, void *ctx) {
                        auto &self = static_cast<PhysicalWriteAttempt &>(inst);
                        auto &wf = *static_cast<Wavefront *>(ctx);
                        RegisterAccess mutable_regs(wf);
                        RegisterAccess const_regs(static_cast<const Wavefront &>(wf));
                        switch (self.operation_) {
                        case Operation::Sgpr:
                          self.rejected = mutable_regs.write_sgpr(self.sgpr_, 1).failed();
                          break;
                        case Operation::Sgpr64:
                          self.rejected = mutable_regs.write_sgpr64(self.sgpr_, 1).failed();
                          break;
                        case Operation::ConstSgpr:
                          self.rejected = const_regs.write_sgpr(self.sgpr_, 1).failed();
                          break;
                        case Operation::ConstSgpr64:
                          self.rejected = const_regs.write_sgpr64(self.sgpr_, 1).failed();
                          break;
                        case Operation::ConstVgpr: {
                          auto region = const_regs.write_vgpr_region(self.vgpr_, 1, 1);
                          self.rejected = !region.valid();
                          region.set_lane(0, 0, 1);
                          break;
                        }
                        case Operation::ConstReadWriteVgpr: {
                          auto region = const_regs.readwrite_vgpr_region(self.vgpr_, 1, 1);
                          self.rejected = !region.write().valid();
                          region.set_linear_word(0, 1);
                          break;
                        }
                        }
                      }),
          operation_(operation), sgpr_(sgpr), vgpr_(vgpr) {}
    bool rejected = false;

  private:
    Operation operation_;
    uint32_t sgpr_;
    uint32_t vgpr_;
  };

  for (Operation operation :
       {Operation::Sgpr, Operation::Sgpr64, Operation::ConstSgpr, Operation::ConstSgpr64,
        Operation::ConstVgpr, Operation::ConstReadWriteVgpr}) {
    SCOPED_TRACE(static_cast<int>(operation));
    const bool pair = operation == Operation::Sgpr64 || operation == Operation::ConstSgpr64;
    PhysicalWriteAttempt instruction(operation, pair ? issuer_last : neighbor_sgpr, neighbor_vgpr);
    std::string detail;
    const bool ignored = operation == Operation::Sgpr || operation == Operation::Sgpr64;
    EXPECT_EQ(fx.cu->execute_instruction(&instruction, *fx.wf, &detail).failed(), !ignored);
    EXPECT_EQ(instruction.rejected, !ignored);
    EXPECT_EQ(fx.wf->instruction_execution_error(),
              ignored ? InstructionExecutionError::None
                      : InstructionExecutionError::InvalidRegisterAccess);
    EXPECT_EQ(detail.empty(), ignored);
    EXPECT_EQ(fx.cu->read_sgpr_storage(issuer_last), 0x11223344u);
    EXPECT_EQ(fx.cu->read_sgpr_storage(neighbor_sgpr), 0x55667788u);
    EXPECT_EQ(fx.cu->read_vgpr(neighbor_vgpr, 0), 0xAABBCCDDu);
    EXPECT_FALSE(neighbor->instruction_execution_failed());
    EXPECT_TRUE(fx.plugin->sgpr_writes.empty());
    EXPECT_TRUE(fx.plugin->writes.empty());
  }
}

TEST(RegisterAccessTest, DecodedScalarWindowTracksWaveReuseAndTupleRedirection) {
  Fixture fx(IsaFamily::Cdna4, 17);
  ASSERT_NE(fx.wf, nullptr);
  const cdna4::Operand source(64, cdna4::OperandType::OPR_SSRC, 15);
  const cdna4::Operand destination(64, cdna4::OperandType::OPR_SDST, 15);
  RegisterAccess registers(*fx.wf);
  EXPECT_TRUE(resolve_scalar_storage_range(*fx.wf, 15, 2));
  EXPECT_FALSE(resolve_scalar_storage_range(*fx.wf, 0, 0));
  EXPECT_FALSE(resolve_scalar_storage_range(*fx.wf, UINT32_MAX, 2));
  registers.write_scalar64(destination, 0x1122334455667788ull);
  EXPECT_EQ(registers.read_scalar64(source), 0x1122334455667788ull);

  fx.cu->free_wavefront_resources(*fx.wf);
  EXPECT_FALSE(resolve_scalar_storage_range(*fx.wf, 0, 1));
  fx.plugin->scalar_reads.clear();
  fx.plugin->scalar_writes.clear();
  registers.write_scalar64(destination, UINT64_MAX);
  EXPECT_EQ(registers.read_scalar64(source), 0u);
  EXPECT_TRUE(fx.plugin->scalar_reads.empty());
  EXPECT_TRUE(fx.plugin->scalar_writes.empty());

  ASSERT_EQ(fx.cu->dispatch_wf(1, 0, 9, kVgprsPerWave), fx.wf);
  EXPECT_EQ(fx.wf->num_sgprs(), 9u);
  EXPECT_TRUE(resolve_scalar_storage_range(*fx.wf, 15, 1));
  EXPECT_FALSE(resolve_scalar_storage_range(*fx.wf, 15, 2));
  fx.cu->write_sgpr(fx.sgpr_base(), 42);
  fx.cu->write_sgpr(fx.sgpr_base() + 1, 0);
  registers.write_scalar(cdna4::Operand(32, cdna4::OperandType::OPR_SDST, 15), 7);
  fx.plugin->scalar_reads.clear();
  fx.plugin->scalar_writes.clear();
  registers.write_scalar64(destination, UINT64_MAX);
  EXPECT_TRUE(fx.plugin->scalar_writes.empty());
  EXPECT_EQ(registers.read_scalar64(source), 42u);
  EXPECT_EQ(fx.plugin->scalar_reads, (std::vector<RegisterRef>{{RegClass::SGPR, 0, 2}}));
  EXPECT_EQ(registers.read_scalar(cdna4::Operand(32, cdna4::OperandType::OPR_SSRC, 15)), 7u);

  fx.plugin->scalar_reads.clear();
  registers.write_scalar(cdna4::Operand(32, cdna4::OperandType::OPR_SDST, 16), 99);
  EXPECT_TRUE(fx.plugin->scalar_writes.empty());
  EXPECT_EQ(registers.read_scalar(cdna4::Operand(32, cdna4::OperandType::OPR_SSRC, 16)), 42u);
  EXPECT_EQ(fx.plugin->scalar_reads, (std::vector<RegisterRef>{{RegClass::SGPR, 0, 1}}));
}

TEST(RegisterAccessTest, DecodedSgprDestinationOutsideStorageBlockIsIgnored) {
  // This artificial 104-SGPR RDNA4 block is smaller than the 106 normal SGPRs
  // specified by RDNA4 ISA section 3.3.1.1, so s104 is valid on hardware.
  Fixture fx(rocjitsu::IsaFamily::Rdna4, kSgprsPerWave, /*wavefront_slots=*/2, kVgprsPerWave,
             /*wave_size=*/32);
  ASSERT_NE(fx.wf, nullptr);
  Wavefront *neighbor = fx.cu->dispatch_wf(/*wg_id=*/1, /*pc=*/0, kSgprsPerWave, kVgprsPerWave);
  ASSERT_NE(neighbor, nullptr);
  ASSERT_EQ(neighbor->sgpr_alloc().base, fx.sgpr_base() + 104);
  const uint32_t neighbor_base = neighbor->sgpr_alloc().base;
  fx.cu->write_sgpr(neighbor_base, 0xAABBCCDDu);
  std::unique_ptr<Decoder> decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);
  constexpr std::array<uint32_t, 2> encoding{0xBEE80081u, 0}; // s_mov_b32 s104, 1
  std::unique_ptr<Instruction> instruction(decode_valid(*decoder, encoding.data()));
  ASSERT_NE(instruction, nullptr);
  std::string detail;
  EXPECT_TRUE(fx.cu->execute_instruction(instruction.get(), *fx.wf, &detail).succeeded());
  EXPECT_TRUE(detail.empty());
  EXPECT_FALSE(fx.wf->instruction_execution_failed());
  EXPECT_EQ(fx.wf->instruction_execution_error_detail(), nullptr);
  EXPECT_EQ(fx.cu->read_sgpr_storage(neighbor_base), 0xAABBCCDDu);
  EXPECT_FALSE(neighbor->instruction_execution_failed());
  EXPECT_TRUE(fx.plugin->sgpr_writes.empty());
}

TEST(RegisterAccessTest, OperandStorePreservesPendingErrorAndRecoversNextInstruction) {
  Fixture fx;
  ASSERT_NE(fx.wf, nullptr);
  const uint32_t destination = fx.vgpr_base() + 4;
  fx.cu->write_vgpr(destination, 0, 0xAABBCCDDu);
  class Store : public Instruction {
  public:
    explicit Store(bool report_error)
        : Instruction(
              "operand_store",
              [](Instruction &inst, void *ctx) {
                auto &self = static_cast<Store &>(inst);
                auto &wf = *static_cast<Wavefront *>(ctx);
                cdna4::Operand dst(32, cdna4::OperandType::OPR_VGPR, 4);
                RegisterAccess::OperandWriteView write = RegisterAccess(wf).write_operand(dst, 1);
                if (self.report_error_) {
                  wf.report_instruction_execution_error(
                      InstructionExecutionError::UnsupportedOperandValue, "original operand error");
                }
                self.failed = publish_words(write, 0, 0x55667788u, 1).failed();
              }),
          report_error_(report_error) {}
    bool failed = false;

  private:
    bool report_error_;
  };
  Store rejected(true);
  std::string detail;
  EXPECT_TRUE(fx.cu->execute_instruction(&rejected, *fx.wf, &detail).failed());
  EXPECT_TRUE(rejected.failed);
  EXPECT_EQ(fx.wf->instruction_execution_error(),
            InstructionExecutionError::UnsupportedOperandValue);
  EXPECT_STREQ(fx.wf->instruction_execution_error_detail(), "original operand error");
  EXPECT_EQ(detail, "original operand error");
  EXPECT_EQ(fx.cu->read_vgpr(destination, 0), 0xAABBCCDDu);
  Store recovered(false);
  EXPECT_TRUE(fx.cu->execute_instruction(&recovered, *fx.wf).succeeded());
  EXPECT_FALSE(recovered.failed);
  EXPECT_FALSE(fx.wf->instruction_execution_failed());
  EXPECT_EQ(fx.wf->instruction_execution_error_detail(), nullptr);
  EXPECT_EQ(fx.cu->read_vgpr(destination, 0), 0x55667788u);
}

} // namespace
