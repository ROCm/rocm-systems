// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/execution_backend.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/register_set.h"
#include "rocjitsu/vm/amdgpu/cu/arithmetic_policy.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/plugins/execution_plugin.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace rocjitsu::amdgpu::arith_test {

class WriteRecorder : public ExecutionPlugin {
public:
  WriteRecorder() : ExecutionPlugin("rj_arith_write_recorder") {}
  struct Write {
    uint32_t reg;
    uint64_t lanes;
    uint8_t bytes;
  };
  void onAmdgpuWriteVgprLanes(const Wavefront *, uint32_t reg, uint64_t lanes,
                              uint8_t bytes) override {
    writes.push_back({reg, lanes, bytes});
  }
  void onAmdgpuReadVgprLanes(const Wavefront *, uint32_t reg, uint64_t lanes,
                             uint8_t bytes) override {
    reads.push_back({reg, lanes, bytes});
  }
  void onAmdgpuReadSgpr(const Wavefront *, uint32_t reg) override { scalar_reads.push_back(reg); }
  void onAmdgpuWriteScalarRegister(const Wavefront *, RegisterRef reg) override {
    scalar_writes.push_back(reg);
  }
  std::vector<RegisterRef> scalar_writes;
  std::vector<uint32_t> scalar_reads;
  std::vector<Write> writes;
  std::vector<Write> reads;
};

// Use one architecture for decoding and execution, with observed register writes.
class BridgeFixture {
public:
  explicit BridgeFixture(bool rdna3, uint32_t lanes = 32,
                         ArithmeticPolicy policy = {.semantics = ArithmeticSemantics::BitExact},
                         uint32_t vgprs = 256);
  explicit BridgeFixture(rocjitsu::IsaFamily arch, uint32_t lanes = 32,
                         ArithmeticPolicy policy = {.semantics = ArithmeticSemantics::BitExact},
                         uint32_t vgprs = 256, uint32_t sgprs = 104);
  ~BridgeFixture();

  uint32_t base() const { return wave->vgpr_alloc().base; }

  ScopedIsaExecutionBackend backend;
  std::unique_ptr<Decoder> decoder;
  GpuMemory memory{"rj_arith_bridge_memory"};
  L2Cache l2{"rj_arith_bridge_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  Wavefront *wave = nullptr;
  WriteRecorder *recorder = nullptr;
};

// These drivers use concrete CDNA operands. Keeping them with the fixture setup
// lets the rest of the bridge tests omit those generated operand definitions.
void check_indexed_vop3_reads();
void check_fp8_sdwa_pending_failure();
void check_bf16_sdwa_pending_failure();
void widen_cdna4_fp6(BridgeFixture &fixture, uint32_t destination, uint32_t source);
void check_fp6_narrow_register_bounds();
void check_gfx1250_tanh_dpp();

} // namespace rocjitsu::amdgpu::arith_test
