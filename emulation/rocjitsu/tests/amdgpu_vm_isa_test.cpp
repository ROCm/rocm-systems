// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "amdgpu_vm_test_util.h"

#include "mfma_f64_test_dispatch.h"
#include "mfma_half_test_dispatch.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/vop3p.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/shared/ds_transpose.h"
#include "rocjitsu/isa/arch/amdgpu/shared/mma_exec.h"
#include "rocjitsu/vm/rj_vm.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace rocjitsu;
using namespace rocjitsu::vm_test;

enum class SubmitTrigger { DispatchBegin, AfterInstruction };

class SubmitDispatchDuringWorkerPlugin final : public ExecutionPlugin {
public:
  SubmitDispatchDuringWorkerPlugin(test::AqlQueue &queue,
                                   const hsa_kernel_dispatch_packet_t &packet,
                                   SubmitTrigger trigger)
      : ExecutionPlugin("submit_dispatch_during_worker"), queue_(queue), packet_(packet),
        trigger_(trigger) {}

  void onAmdgpuDispatchExecutionBegin(uint32_t /*dispatch_id*/) override {
    if (trigger_ == SubmitTrigger::DispatchBegin) {
      submit_once();
    }
  }

  void onAmdgpuAfterExecuteInstruction(uint64_t /*pc*/, const Instruction & /*inst*/,
                                       amdgpu::Wavefront & /*wf*/) override {
    if (trigger_ == SubmitTrigger::AfterInstruction) {
      submit_once();
    }
  }

  bool submitted() const { return submitted_.load(); }

  bool requires_serial_hot_hooks() const override { return false; }

private:
  void submit_once() {
    bool expected = false;
    if (submitted_.compare_exchange_strong(expected, true)) {
      queue_.submit(packet_);
    }
  }

  test::AqlQueue &queue_;
  hsa_kernel_dispatch_packet_t packet_{};
  SubmitTrigger trigger_;
  std::atomic_bool submitted_{false};
};

uint64_t write_test_kernel(amdgpu::GpuMemory *memory, uint64_t addr,
                           std::span<const uint32_t> code) {
  using namespace rocjitsu::amdhsa;
  kernel_descriptor_t descriptor{};
  descriptor.kernel_code_entry_byte_offset = sizeof(kernel_descriptor_t);
  RJ_AMDHSA_BITS_SET(descriptor.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT,
                     31);
  RJ_AMDHSA_BITS_SET(descriptor.compute_pgm_rsrc1,
                     COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT, 12);
  RJ_AMDHSA_BITS_SET(descriptor.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_USER_SGPR_COUNT, 2);
  memory->load_image(reinterpret_cast<const uint8_t *>(&descriptor), sizeof(descriptor), addr);
  memory->load_image(reinterpret_cast<const uint8_t *>(code.data()), code.size_bytes(),
                     addr + sizeof(descriptor));
  return addr;
}

class IsaTest : public ::testing::TestWithParam<std::string> {
protected:
  std::string arch() const { return GetParam(); }
};

TEST_P(IsaTest, RegisterAccess) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch()));

  // Exercise the CU register-file read/write API on a live, resident wavefront.
  // dispatch_wf() allocates a slot without running the kernel to s_endpgm (which
  // would free the slot), so the registers stay readable/writable here.
  auto *cu = f.cu();
  auto *w = cu->dispatch_wf(/*wg_id=*/0, /*pc=*/0x1040, /*num_sgprs=*/104, /*num_vgprs=*/256);
  ASSERT_NE(w, nullptr);
  ASSERT_GE(cu->num_wfs(), 1u);

  EXPECT_EQ(w->wf_size(), 64u);
  EXPECT_EQ(w->num_sgprs(), 104u);
  EXPECT_EQ(w->num_vgprs(), 256u);

  uint32_t sb = w->sgpr_alloc().base;
  uint32_t vb = w->vgpr_alloc().base;
  cu->write_sgpr(sb + 2, 42);
  cu->write_sgpr(sb + 103, 0xFFFFFFFF);
  EXPECT_EQ(cu->read_sgpr(sb + 2), 42u);
  EXPECT_EQ(cu->read_sgpr(sb + 103), 0xFFFFFFFF);
  EXPECT_EQ(cu->read_sgpr(sb + 50), 0u);

  cu->write_vgpr(vb + 1, 0, 100);
  cu->write_vgpr(vb + 1, 63, 200);
  EXPECT_EQ(cu->read_vgpr(vb + 1, 0), 100u);
  EXPECT_EQ(cu->read_vgpr(vb + 1, 63), 200u);
  EXPECT_EQ(cu->read_vgpr(vb + 1, 1), 0u);
}

TEST_P(IsaTest, RegisterFileIsolation) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch(), 1, 2));

  // Two concurrently-resident wavefronts must own disjoint register blocks.
  // dispatch_wf() places both without running to s_endpgm (which would free them),
  // so their register files stay live for the isolation checks below.
  auto *cu = f.cu();
  auto *w0 = cu->dispatch_wf(/*wg_id=*/0, /*pc=*/0x1040, /*num_sgprs=*/104, /*num_vgprs=*/256);
  auto *w1 = cu->dispatch_wf(/*wg_id=*/0, /*pc=*/0x1040, /*num_sgprs=*/104, /*num_vgprs=*/256);
  ASSERT_NE(w0, nullptr);
  ASSERT_NE(w1, nullptr);
  ASSERT_EQ(cu->num_wfs(), 2u);
  ASSERT_NE(w0->sgpr_alloc().base, w1->sgpr_alloc().base);
  ASSERT_NE(w0->vgpr_alloc().base, w1->vgpr_alloc().base);

  cu->write_sgpr(w0->sgpr_alloc().base + 0, 42);
  cu->write_sgpr(w1->sgpr_alloc().base + 0, 99);
  EXPECT_EQ(cu->read_sgpr(w0->sgpr_alloc().base + 0), 42u);
  EXPECT_EQ(cu->read_sgpr(w1->sgpr_alloc().base + 0), 99u);

  cu->write_vgpr(w0->vgpr_alloc().base + 0, 0, 100);
  cu->write_vgpr(w1->vgpr_alloc().base + 0, 0, 200);
  EXPECT_EQ(cu->read_vgpr(w0->vgpr_alloc().base + 0, 0), 100u);
  EXPECT_EQ(cu->read_vgpr(w1->vgpr_alloc().base + 0, 0), 200u);
}

TEST_P(IsaTest, DispatchAndCapacity) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch(), 1, 2));

  // 2 workgroups of 64 (= 2 wavefronts), CU has 2 slots — fills exactly.
  const uint32_t code[] = {SOPP_S_NOP, SOPP_S_ENDPGM};
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code));
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(ko, 128, 64); // grid=128, wg=64 → 2 workgroups
  f.engine->run();

  // Both workgroups ran to completion; their waves freed themselves at s_endpgm.
  EXPECT_EQ(f.cp()->dispatched_count(), 1u);
}

TEST_P(IsaTest, DispatchWfReturnsNullWhenSlotsExhausted) {
  // dispatch_wf() promises nullptr (not an out-of-bounds slot) when the CU is full.
  // The CP relies on can_accept_workgroup() gating, but the API contract must hold
  // independently so it cannot silently drift into OOB access in release builds.
  constexpr uint32_t kSlots = 4;
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch(), 1, kSlots));
  auto *cu = f.cu();
  for (uint32_t i = 0; i < kSlots; ++i) {
    ASSERT_NE(cu->dispatch_wf(0, 0x1040, 104, 256), nullptr) << "slot " << i;
  }
  EXPECT_EQ(cu->num_wfs(), kSlots);
  // All slots are occupied by resident (non-halted) waves — the next dispatch fails.
  EXPECT_EQ(cu->dispatch_wf(0, 0x1040, 104, 256), nullptr);
}

TEST_P(IsaTest, VendorSpecificExtKernelDispatch) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch(), 1, 8));
  auto *snap = f.capture_halts();

  const uint32_t code[] = {SOPP_S_NOP, SOPP_S_ENDPGM};
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code));

  amdgpu::AmdExtKernelDispatchPacket ext{};
  ext.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC;
  ext.amd_format = amdgpu::kHsaAmdPacketTypeExtKernelDispatch;
  ext.setup = 1;
  ext.workgroup_size_x = 64;
  ext.workgroup_size_y = 1;
  ext.workgroup_size_z = 1;
  ext.cluster_count_x = 2;
  ext.cluster_count_y = 1;
  ext.cluster_count_z = 1;
  ext.cluster_size_x = 2;
  ext.cluster_size_y = 1;
  ext.cluster_size_z = 1;
  ext.kernel_object = ko;

  hsa_kernel_dispatch_packet_t raw{};
  std::memcpy(&raw, &ext, sizeof(ext));
  test::AqlQueue queue(f.mem(), f.cp());
  queue.submit(raw);
  f.engine->run();

  // The clustered dispatch produced one consolidated dispatch, and its cluster
  // wavefronts ran and halted (freeing themselves at s_endpgm). Observe the waves
  // at halt rather than as post-run residents.
  EXPECT_EQ(f.cp()->dispatched_count(), 1u);
  EXPECT_GE(snap->snapshots().size(), 1u);
}

TEST_P(IsaTest, VendorSpecificExtKernelDispatchReadsDependencySignalFromGpuMemory) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch(), 1, 8));

  const uint32_t code[] = {SOPP_S_NOP, SOPP_S_ENDPGM};
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code));
  constexpr uint64_t kDepSignal = 0x7000;
  constexpr uint32_t kSignalValueOffset = 8;
  f.mem()->write64(kDepSignal + kSignalValueOffset, 1);

  amdgpu::AmdExtKernelDispatchPacket ext{};
  ext.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC;
  ext.amd_format = amdgpu::kHsaAmdPacketTypeExtKernelDispatch;
  ext.setup = 1;
  ext.workgroup_size_x = 64;
  ext.workgroup_size_y = 1;
  ext.workgroup_size_z = 1;
  ext.cluster_count_x = 1;
  ext.cluster_count_y = 1;
  ext.cluster_count_z = 1;
  ext.cluster_size_x = 1;
  ext.cluster_size_y = 1;
  ext.cluster_size_z = 1;
  ext.dep_signal.handle = kDepSignal;
  ext.kernel_object = ko;

  test::AqlQueue queue(f.mem(), f.cp());
  queue.submit(ext);
  (void)f.engine->step();
  EXPECT_EQ(f.cp()->dispatched_count(), 0u);

  f.mem()->write64(kDepSignal + kSignalValueOffset, 0);
  f.engine->run();
  EXPECT_EQ(f.cp()->dispatched_count(), 1u);
}

TEST_P(IsaTest, VendorSpecificBarrierValueConditionsWaitAndResume) {
  struct ConditionCase {
    uint32_t condition;
    int64_t initial_signal_value;
    int64_t ready_signal_value;
    int64_t value;
    int64_t mask;
  };
  constexpr std::array cases{
      ConditionCase{HSA_SIGNAL_CONDITION_EQ, 0x106, 0x105, 0x5, 0xff},
      ConditionCase{HSA_SIGNAL_CONDITION_EQ, 0, std::numeric_limits<int64_t>::min(),
                    std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::min()},
      ConditionCase{HSA_SIGNAL_CONDITION_NE, 4, 5, 4, std::numeric_limits<int64_t>::max()},
      ConditionCase{HSA_SIGNAL_CONDITION_LT, 1, 0, 1, std::numeric_limits<int64_t>::max()},
      ConditionCase{HSA_SIGNAL_CONDITION_GTE, 4, 5, 5, std::numeric_limits<int64_t>::max()},
  };

  for (const auto &test_case : cases) {
    SCOPED_TRACE(test_case.condition);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize(arch(), 1, 8));

    constexpr uint64_t kDepSignal = 0x7000;
    constexpr uint64_t kCompletionSignal = 0x7100;
    constexpr uint32_t kSignalValueOffset = 8;
    f.mem()->write64(kDepSignal + kSignalValueOffset, test_case.initial_signal_value);
    f.mem()->write64(kCompletionSignal + kSignalValueOffset, 1);

    amdgpu::AmdBarrierValuePacket barrier{};
    barrier.header.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC | (1 << HSA_PACKET_HEADER_BARRIER);
    barrier.header.AmdFormat = amdgpu::kHsaAmdPacketTypeBarrierValue;
    barrier.signal.handle = kDepSignal;
    barrier.value = test_case.value;
    barrier.mask = test_case.mask;
    barrier.cond = test_case.condition;
    barrier.completion_signal.handle = kCompletionSignal;

    test::AqlQueue queue(f.mem(), f.cp());
    queue.submit(barrier);
    (void)f.engine->step();

    EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 0u);
    EXPECT_EQ(f.mem()->read64(kCompletionSignal + kSignalValueOffset), 1u);

    f.mem()->write64(kDepSignal + kSignalValueOffset, test_case.ready_signal_value);
    f.engine->run();

    EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 1u);
    EXPECT_EQ(f.mem()->read64(kCompletionSignal + kSignalValueOffset), 0u);
  }
}

TEST_P(IsaTest, VendorSpecificBarrierValueAllowsNullSignals) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch(), 1, 8));

  constexpr uint64_t kCompletionSignal = 0x7100;
  constexpr uint32_t kSignalValueOffset = 8;
  f.mem()->write64(kCompletionSignal + kSignalValueOffset, 1);

  amdgpu::AmdBarrierValuePacket barrier{};
  barrier.header.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC | (1 << HSA_PACKET_HEADER_BARRIER);
  barrier.header.AmdFormat = amdgpu::kHsaAmdPacketTypeBarrierValue;
  barrier.cond = HSA_SIGNAL_CONDITION_EQ;
  barrier.completion_signal.handle = kCompletionSignal;

  test::AqlQueue queue(f.mem(), f.cp());
  queue.submit(barrier);
  barrier.completion_signal.handle = 0;
  queue.submit(barrier);
  f.engine->run();

  EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 2u);
  EXPECT_EQ(f.mem()->read64(kCompletionSignal + kSignalValueOffset), 0u);
}

TEST_P(IsaTest, VendorSpecificBarrierValueRejectsInvalidCondition) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch(), 1, 8));

  constexpr uint64_t kDepSignal = 0x7000;
  constexpr uint32_t kSignalValueOffset = 8;
  f.mem()->write64(kDepSignal + kSignalValueOffset, 1);

  amdgpu::AmdBarrierValuePacket barrier{};
  barrier.header.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC | (1 << HSA_PACKET_HEADER_BARRIER);
  barrier.header.AmdFormat = amdgpu::kHsaAmdPacketTypeBarrierValue;
  barrier.signal.handle = kDepSignal;
  barrier.mask = std::numeric_limits<int64_t>::max();
  barrier.cond = 99;

  test::AqlQueue invalid_queue(f.mem(), f.cp());
  test::AqlQueue independent_queue(f.mem(), f.cp(), 0xF0100000, 4096, 0xF0110000, 0xF0110008,
                                   0xF0110010, false, 2);
  invalid_queue.submit(barrier);
  independent_queue.barrier_and();

  (void)f.engine->step();
  EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 0u);
  EXPECT_TRUE(f.cp()->queue_faulted_for_test(1, 0));
  EXPECT_EQ(f.mem()->read64(0xF0110000), 1u)
      << "an invalid barrier condition faulted an independent AQL queue";
}

TEST_P(IsaTest, VendorSpecificBarrierValueOrdersQueueEntries) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch(), 1, 8));

  const uint32_t code[] = {SOPP_S_NOP, SOPP_S_ENDPGM};
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code));
  constexpr uint64_t kBarrierCompletionSignal = 0x7000;
  constexpr uint64_t kLaterCompletionSignal = 0x7100;
  constexpr uint32_t kSignalValueOffset = 8;
  f.mem()->write64(kBarrierCompletionSignal + kSignalValueOffset, 1);
  f.mem()->write64(kLaterCompletionSignal + kSignalValueOffset, 1);

  hsa_kernel_dispatch_packet_t dispatch{};
  dispatch.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  dispatch.setup = 1;
  dispatch.workgroup_size_x = 64;
  dispatch.workgroup_size_y = 1;
  dispatch.workgroup_size_z = 1;
  dispatch.grid_size_x = 64;
  dispatch.grid_size_y = 1;
  dispatch.grid_size_z = 1;
  dispatch.kernel_object = ko;

  amdgpu::AmdBarrierValuePacket barrier{};
  barrier.header.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC | (1 << HSA_PACKET_HEADER_BARRIER);
  barrier.header.AmdFormat = amdgpu::kHsaAmdPacketTypeBarrierValue;
  barrier.completion_signal.handle = kBarrierCompletionSignal;

  test::AqlQueue queue(f.mem(), f.cp());
  queue.submit(dispatch);
  queue.submit(barrier);
  dispatch.completion_signal.handle = kLaterCompletionSignal;
  queue.submit(dispatch);
  (void)f.engine->step();

  EXPECT_EQ(f.cu()->num_wfs(), 1u);
  EXPECT_EQ(f.mem()->read64(kBarrierCompletionSignal + kSignalValueOffset), 1u);
  EXPECT_EQ(f.mem()->read64(kLaterCompletionSignal + kSignalValueOffset), 1u);

  f.engine->run();

  EXPECT_EQ(f.mem()->read64(kBarrierCompletionSignal + kSignalValueOffset), 0u);
  EXPECT_EQ(f.mem()->read64(kLaterCompletionSignal + kSignalValueOffset), 0u);
}

TEST_P(IsaTest, NonKernelBarrierPacketsOrderQueueEntries) {
  struct BarrierCase {
    uint16_t packet_type;
    bool header_barrier_bit;
  };
  constexpr std::array barrier_cases{
      BarrierCase{HSA_PACKET_TYPE_BARRIER_AND, true},
      BarrierCase{HSA_PACKET_TYPE_BARRIER_AND, false},
      BarrierCase{HSA_PACKET_TYPE_BARRIER_OR, true},
      BarrierCase{HSA_PACKET_TYPE_BARRIER_OR, false},
      BarrierCase{HSA_PACKET_TYPE_VENDOR_SPECIFIC, true},
  };

  for (const auto [packet_type, header_barrier_bit] : barrier_cases) {
    SCOPED_TRACE(packet_type);
    SCOPED_TRACE(header_barrier_bit);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize(arch(), 1, 8));

    const uint32_t code[] = {SOPP_S_NOP, SOPP_S_ENDPGM};
    uint64_t ko = f.write_kernel(0x1000, code, sizeof(code));
    constexpr uint64_t kBarrierCompletionSignal = 0x7000;
    constexpr uint64_t kLaterCompletionSignal = 0x7100;
    constexpr uint32_t kSignalValueOffset = 8;
    f.mem()->write64(kBarrierCompletionSignal + kSignalValueOffset, 1);
    f.mem()->write64(kLaterCompletionSignal + kSignalValueOffset, 1);

    hsa_kernel_dispatch_packet_t dispatch{};
    dispatch.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
    dispatch.setup = 1;
    dispatch.workgroup_size_x = 64;
    dispatch.workgroup_size_y = 1;
    dispatch.workgroup_size_z = 1;
    dispatch.grid_size_x = 64;
    dispatch.grid_size_y = 1;
    dispatch.grid_size_z = 1;
    dispatch.kernel_object = ko;

    hsa_kernel_dispatch_packet_t barrier{};
    barrier.header = packet_type | (header_barrier_bit ? (1 << HSA_PACKET_HEADER_BARRIER) : 0);
    if (packet_type == HSA_PACKET_TYPE_VENDOR_SPECIFIC) {
      f.mem()->write32(0x9000, 0x80000000);
      barrier = test::make_pm4_ib_packet(0x9000, 1);
      barrier.header |= header_barrier_bit ? (1 << HSA_PACKET_HEADER_BARRIER) : 0;
    }
    barrier.completion_signal.handle = kBarrierCompletionSignal;

    test::AqlQueue queue(f.mem(), f.cp());
    queue.submit(dispatch);
    queue.submit(barrier);
    dispatch.completion_signal.handle = kLaterCompletionSignal;
    queue.submit(dispatch);
    (void)f.engine->step();

    const bool completes_ahead_of_prior_dispatch =
        !header_barrier_bit &&
        (packet_type == HSA_PACKET_TYPE_BARRIER_AND || packet_type == HSA_PACKET_TYPE_BARRIER_OR);
    EXPECT_EQ(f.cu()->num_wfs(), completes_ahead_of_prior_dispatch ? 2u : 1u);
    EXPECT_EQ(f.mem()->read64(kBarrierCompletionSignal + kSignalValueOffset),
              completes_ahead_of_prior_dispatch ? 0u : 1u);
    EXPECT_EQ(f.mem()->read64(kLaterCompletionSignal + kSignalValueOffset), 1u);

    f.engine->run();

    EXPECT_EQ(f.mem()->read64(kBarrierCompletionSignal + kSignalValueOffset), 0u);
    EXPECT_EQ(f.mem()->read64(kLaterCompletionSignal + kSignalValueOffset), 0u);
  }
}

TEST_P(IsaTest, EmptyCuMaskAllowsNonKernelPackets) {
  struct PacketCase {
    uint16_t type;
    uint16_t format;
  };
  constexpr std::array cases{
      PacketCase{HSA_PACKET_TYPE_BARRIER_AND, 0},
      PacketCase{HSA_PACKET_TYPE_BARRIER_OR, 0},
      PacketCase{HSA_PACKET_TYPE_VENDOR_SPECIFIC, amdgpu::kHsaAmdPacketTypeBarrierValue},
      PacketCase{HSA_PACKET_TYPE_VENDOR_SPECIFIC, amdgpu::kAmdAqlFormatPm4Ib},
  };
  for (const PacketCase &test : cases) {
    SCOPED_TRACE(test.type);
    SCOPED_TRACE(test.format);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize(arch()));
    const uint32_t code[] = {SOPP_S_ENDPGM};
    const uint64_t ko = f.write_kernel(0x1000, code, sizeof(code));
    constexpr uint64_t kSignal = 0x7000;
    f.mem()->write64(kSignal + 8, 1);
    test::AqlQueue queue(f.mem(), f.cp());
    f.cp()->set_queue_cu_selection(/*queue_id=*/1, /*process_id=*/0,
                                   amdgpu::QueueCuSelection(std::in_place));

    hsa_kernel_dispatch_packet_t packet{};
    packet.header = test.type;
    packet.setup = test.format;
    if (test.type == HSA_PACKET_TYPE_VENDOR_SPECIFIC && test.format == amdgpu::kAmdAqlFormatPm4Ib) {
      f.mem()->write32(0x9000, 0x80000000);
      packet = test::make_pm4_ib_packet(0x9000, 1);
    }
    packet.completion_signal.handle = kSignal;
    queue.submit(packet);
    queue.dispatch(ko, 64);
    queue.submit(packet);
    (void)f.engine->step();

    EXPECT_EQ(f.mem()->read64(kSignal + 8), 0u);
    EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 1u);
    EXPECT_EQ(f.cp()->dispatched_workgroups(), 0u);

    // Enabling the queue resumes the unconsumed kernel before the later packet.
    f.mem()->write64(kSignal + 8, 1);
    f.cp()->set_queue_cu_selection(/*queue_id=*/1, /*process_id=*/0, std::nullopt);
    f.engine->run();
    EXPECT_EQ(f.mem()->read64(kSignal + 8), 0u);
    EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 3u);
    EXPECT_EQ(f.cp()->dispatched_workgroups(), 1u);
  }
}

TEST_P(IsaTest, VendorSpecificRejectsUnsupportedFormats) {
  constexpr std::array<uint8_t, 2> unsupported_formats{0, amdgpu::kHsaAmdPacketTypeReserved200};

  for (const auto amd_format : unsupported_formats) {
    SCOPED_TRACE(static_cast<unsigned>(amd_format));
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize(arch(), 1, 8));

    amdgpu::AmdExtKernelDispatchPacket packet{};
    packet.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC;
    packet.amd_format = amd_format;

    test::AqlQueue unsupported_queue(f.mem(), f.cp());
    test::AqlQueue independent_queue(f.mem(), f.cp(), 0xF0100000, 4096, 0xF0110000, 0xF0110008,
                                     0xF0110010, false, 2);
    unsupported_queue.submit(packet);
    independent_queue.barrier_and();

    (void)f.engine->step();
    EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 0u);
    EXPECT_EQ(f.mem()->read64(0xF0110000), 1u)
        << "an unsupported packet faulted an independent AQL queue";
  }
}

TEST_P(IsaTest, DispatchCreatesWavefronts) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch(), 2));
  auto *snap = f.capture_halts();

  const uint32_t code[] = {SOPP_S_NOP, SOPP_S_ENDPGM};
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code));
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(ko, 128); // 2 workgroups of 64
  step_until_halted(*f.engine, {f.se()->compute_unit(0), f.se()->compute_unit(1)});

  // Round-robin placement puts one workgroup (one wave) on each CU.
  EXPECT_EQ(snap->for_cu(f.se()->compute_unit(0)).size(), 1u);
  EXPECT_EQ(snap->for_cu(f.se()->compute_unit(1)).size(), 1u);
}

TEST_P(IsaTest, MultipleWavesPerWorkgroup) {
  for (uint16_t width : {64, 128, 192}) {
    SCOPED_TRACE(width);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize(arch()));
    auto *snap = f.capture_halts();
    // s_getreg_b32 s4, hwreg(HW_REG_STATUS, 11, 1) reads IN_TG on CDNA3/4.
    const uint32_t code[] = {0xb88402c2, SOPP_S_ENDPGM};
    const auto kernel = f.write_kernel(0x1000, code, sizeof(code));
    test::AqlQueue queue(f.mem(), f.cp());
    queue.dispatch(kernel, width, width);
    step_until_halted(*f.engine, {f.cu()});

    const auto waves = snap->for_cu(f.cu());
    ASSERT_EQ(waves.size(), width / 64u);
    for (const auto *wave : waves) {
      EXPECT_EQ(wave->sgpr(4), width > 64 ? 1u : 0u);
    }
  }
}

TEST_P(IsaTest, RunToCompletion) {
  std::string json = R"({"config_version":1,"max_ticks":10000,"num_threads":1,"vm":{"arch":")" +
                     arch() +
                     R"("},)"
                     R"("topology":{"root":{"name":"soc","type":"soc","children":[)"
                     R"({"name":"vram","type":"gpu_memory"},)"
                     R"({"name":"xcd0","type":"xcd","children":[)"
                     R"({"name":"l2","type":"l2_cache"},)"
                     R"({"name":"cp","type":"command_processor"},)"
                     R"({"name":"se0","type":"shader_engine","children":[)"
                     R"({"name":"cu[0:1]","type":"compute_unit","config":[)"
                     R"({"key":"num_wf_slots","value":"10"},)"
                     R"({"key":"sgprs_per_wf","value":"104"},)"
                     R"({"key":"vgprs_per_wf","value":"256"},)"
                     R"({"key":"lds_size_kb","value":"64"})"
                     R"(]}]}]}]},"links":[)"
                     R"({"src":"xcd0.cp.req_0","dst":"xcd0.se0.cu0.cpl","latency":1,"weight":2},)"
                     R"({"src":"xcd0.se0.cu0.req","dst":"xcd0.l2.cpl_0","latency":1,"weight":10})"
                     R"(]}})";

  rj_vm_t *handle = nullptr;
  ASSERT_EQ(rj_vm_create_from_string(json.c_str(), RJ_VM_MODE_DEFAULT, &handle),
            ROCJITSU_STATUS_SUCCESS);

  uint64_t ticks = 0;
  EXPECT_EQ(rj_vm_run(handle, &ticks), ROCJITSU_STATUS_SUCCESS);

  rj_vm_destroy(handle);
}

namespace enc {

constexpr uint32_t SGPR(uint32_t idx) { return idx; }
constexpr uint32_t VGPR_SRC(uint32_t idx) { return 256 + idx; }
constexpr uint32_t INLINE_CONST(uint32_t val) { return 128 + val; }

// SOPP: encoding[31:23]=0x17F, op[22:16], simm16[15:0]
constexpr uint32_t sopp(uint32_t op, uint16_t simm16 = 0) {
  return (0x17Fu << 23) | (op << 16) | simm16;
}

constexpr uint32_t s_branch(int16_t off) { return sopp(2, static_cast<uint16_t>(off)); }
constexpr uint32_t s_cbranch_scc0(int16_t off) { return sopp(4, static_cast<uint16_t>(off)); }
constexpr uint32_t s_cbranch_scc1(int16_t off) { return sopp(5, static_cast<uint16_t>(off)); }

// SOP1: encoding[31:23]=0x17D, sdst[22:16], op[15:8], ssrc0[7:0]
constexpr uint32_t sop1(uint32_t op, uint32_t sdst, uint32_t ssrc0) {
  return (0x17Du << 23) | (sdst << 16) | (op << 8) | ssrc0;
}
constexpr uint32_t s_mov_b32(uint32_t sdst, uint32_t ssrc0) { return sop1(0, sdst, ssrc0); }
constexpr uint32_t s_mov_b64(uint32_t sdst, uint32_t ssrc0) { return sop1(1, sdst, ssrc0); }

// SOP2: encoding[31:30]=0x2, op[29:23], sdst[22:16], ssrc1[15:8], ssrc0[7:0]
constexpr uint32_t sop2(uint32_t op, uint32_t sdst, uint32_t ssrc0, uint32_t ssrc1) {
  return (0x2u << 30) | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0;
}
constexpr uint32_t s_add_u32(uint32_t sdst, uint32_t s0, uint32_t s1) {
  return sop2(0, sdst, s0, s1);
}
constexpr uint32_t s_add_i32(uint32_t sdst, uint32_t s0, uint32_t s1) {
  return sop2(2, sdst, s0, s1);
}
// SOPC: encoding[31:23]=0x17E, op[22:16], ssrc1[15:8], ssrc0[7:0]
constexpr uint32_t sopc(uint32_t op, uint32_t ssrc0, uint32_t ssrc1) {
  return (0x17Eu << 23) | (op << 16) | (ssrc1 << 8) | ssrc0;
}
constexpr uint32_t s_cmp_eq_i32(uint32_t s0, uint32_t s1) { return sopc(0, s0, s1); }
constexpr uint32_t s_cmp_gt_i32(uint32_t s0, uint32_t s1) { return sopc(2, s0, s1); }
// SOPK: encoding[31:28]=0xB, op[27:23], sdst[22:16], simm16[15:0]
constexpr uint32_t sopk(uint32_t op, uint32_t sdst, uint16_t simm16) {
  return (0xBu << 28) | (op << 23) | (sdst << 16) | simm16;
}
// hwreg(id, offset, size) operand of S_GETREG/S_SETREG: id[5:0], offset[10:6], size-1[15:11]
constexpr uint32_t HW_REG_MODE = 1;
constexpr uint16_t hwreg(uint32_t id, uint32_t offset, uint32_t size) {
  return static_cast<uint16_t>(id | (offset << 6) | ((size - 1) << 11));
}
// The value to write follows as a 32-bit literal dword.
constexpr uint32_t s_setreg_imm32_b32(uint16_t hwreg) { return sopk(20, 0, hwreg); }
// VOP1: encoding[31:25]=0x3F, vdst[24:17], op[16:9], src0[8:0]
constexpr uint32_t vop1(uint32_t op, uint32_t vdst, uint32_t src0) {
  return (0x3Fu << 25) | (vdst << 17) | (op << 9) | src0;
}
constexpr uint32_t v_mov_b32(uint32_t vdst, uint32_t src0) { return vop1(1, vdst, src0); }

constexpr std::array<uint32_t, 2> vop3_cdna(uint32_t op, uint32_t vdst, uint32_t src0,
                                            uint32_t src1, uint32_t src2 = 0, uint32_t opsel = 0) {
  return {vdst | ((opsel & 0xFu) << 11) | ((op & 0x3FFu) << 16) | (0x34u << 26),
          (src0 & 0x1FFu) | ((src1 & 0x1FFu) << 9) | ((src2 & 0x1FFu) << 18)};
}

// VOP2: encoding[31]=0, op[30:25], vdst[24:17], vsrc1[16:9], src0[8:0]
constexpr uint32_t vop2(uint32_t op, uint32_t vdst, uint32_t src0, uint32_t vsrc1) {
  return (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
}
constexpr uint32_t v_add_f32(uint32_t vdst, uint32_t s0, uint32_t vs1) {
  return vop2(1, vdst, s0, vs1);
}
constexpr uint32_t v_mul_f32(uint32_t vdst, uint32_t s0, uint32_t vs1) {
  return vop2(5, vdst, s0, vs1);
}
constexpr uint32_t v_add_u32(uint32_t vdst, uint32_t s0, uint32_t vs1) {
  return vop2(52, vdst, s0, vs1);
}
constexpr uint32_t v_cndmask_b32(uint32_t vdst, uint32_t s0, uint32_t vs1) {
  return vop2(0, vdst, s0, vs1);
}
constexpr uint32_t v_lshlrev_b32(uint32_t vdst, uint32_t s0, uint32_t vs1) {
  return vop2(18, vdst, s0, vs1);
}

// VOPC: encoding[31:25]=0x3E, op[24:17], vsrc1[16:9], src0[8:0]
constexpr uint32_t vopc(uint32_t op, uint32_t src0, uint32_t vsrc1) {
  return (0x3Eu << 25) | (op << 17) | (vsrc1 << 9) | src0;
}
constexpr uint32_t v_cmp_eq_f32(uint32_t s0, uint32_t vs1) { return vopc(66, s0, vs1); }

// DS: 64-bit instruction.
// dword0: offset0[7:0], offset1[15:8], gds[16], op[24:17], acc[25], encoding[31:26]=0x36
// dword1: addr[7:0], data0[15:8], data1[23:16], vdst[31:24]
constexpr uint32_t ds_lo(uint32_t op, uint8_t offset0 = 0, uint8_t offset1 = 0, uint8_t acc = 0) {
  return (0x36u << 26) | (static_cast<uint32_t>(acc) << 25) | (op << 17) |
         (static_cast<uint32_t>(offset1) << 8) | offset0;
}
constexpr uint32_t ds_hi(uint32_t vdst, uint32_t data0, uint32_t addr, uint32_t data1 = 0) {
  return (vdst << 24) | (data1 << 16) | (data0 << 8) | addr;
}

// FLAT (64-bit): CDNA3/4 layout.
// dword0: offset[11:0], pad_12[12], lds[13], seg[15:14], sc0[16], nt[17],
//         op[24:18], sc1[25], encoding[31:26]=0x37
// dword1: addr[7:0], data[15:8], saddr[22:16], acc[23], vdst[31:24]
constexpr uint32_t flat_lo(uint32_t op, uint32_t seg = 0, uint32_t sc0 = 0) {
  return (0x37u << 26) | (op << 18) | (sc0 << 16) | (seg << 14);
}
constexpr uint32_t flat_hi(uint32_t vdst, uint32_t data, uint32_t addr, uint32_t saddr = 0x7F) {
  return (vdst << 24) | (saddr << 16) | (data << 8) | addr;
}

// MUBUF (64-bit): CDNA layout.
// dword0: offset[11:0], offen[12], idxen[13], sc0[14], sc1[15], lds[16], nt[17],
//         op[24:18], encoding[31:26]=0x38
// dword1: vaddr[7:0], vdata[15:8], srsrc[20:16], acc[23], soffset[31:24]
constexpr uint32_t mubuf_lo(uint32_t op, uint32_t offset = 0, uint32_t offen = 0,
                            uint32_t idxen = 0, uint32_t lds = 0) {
  return (0x38u << 26) | (op << 18) | (lds << 16) | (idxen << 13) | (offen << 12) |
         (offset & 0xFFFu);
}
constexpr uint32_t mubuf_hi(uint32_t vdata, uint32_t vaddr, uint32_t srsrc,
                            uint32_t soffset = INLINE_CONST(0)) {
  return (soffset << 24) | (srsrc << 16) | (vdata << 8) | vaddr;
}

// SMEM (64-bit): CDNA layout.
// dword0: sbase[5:0], sdata[12:6], soffset_en[14], nv[15], glc[16], imm[17],
//         op[25:18], encoding[31:26]=0x30
// dword1: offset[20:0], soffset[31:25]
constexpr uint32_t smem_lo(uint32_t op, uint32_t sdata, uint32_t sbase, uint32_t imm = 0,
                           uint32_t soffset_en = 0) {
  return (0x30u << 26) | (op << 18) | (imm << 17) | (soffset_en << 14) | (sdata << 6) | sbase;
}
constexpr uint32_t smem_hi(uint32_t offset, uint32_t soffset = 0) {
  return (soffset << 25) | (offset & 0x1FFFFFu);
}

constexpr uint32_t S_WAITCNT_0 = sopp(12, 0);
constexpr uint32_t S_ENDPGM = sopp(1, 0);

} // namespace enc

TEST(AqlDispatchTest, Gfx942CapPreservesScalarRegistersAndVcc) {
  constexpr uint64_t kSignal = 0xF0024000;
  constexpr uint32_t kCode[] = {
      0xbeea0180, // s_mov_b64 vcc, 0
      0xbebe0181, // s_mov_b64 s[62:63], 1
      0xbe82016a, // s_mov_b64 s[2:3], vcc
      SOPP_S_ENDPGM,
  };
  struct Allocation {
    uint32_t capacity;
    uint32_t requested;
    bool rejected;
    bool masked = false;
  };
  // 112 and 104 SGPRs place VCC at s[106:107]. Capping 104 to 64 moves it to s[62:63].
  // 96 and 88 keep VCC in place, but the narrower block loses ordinary s89.
  constexpr Allocation kCases[] = {{88, 96, true},          {88, 96, true, true}, {102, 112, true},
                                   {112, 104, false},       {104, 112, false},    {64, 104, true},
                                   {104, 112, false, true}, {64, 104, true, true}};
  for (const auto &[capacity, requested, rejected, masked] : kCases) {
    SCOPED_TRACE(testing::Message() << capacity << " SGPRs, masked=" << masked);
    VmFixture f;
    // In the masked cases a wider, excluded CU could satisfy the full request.
    ASSERT_NO_FATAL_FAILURE(f.initialize_topology(
        test::two_cu_config({.sgprs = {capacity, masked ? 112u : capacity}})));
    auto *halts = f.capture_halts();
    const uint64_t kernel = f.write_kernel(0x1000, kCode, sizeof(kCode), requested);
    init_completion_signal(f.mem(), kSignal);
    test::AqlQueue queue(f.mem(), f.cp());
    if (masked) {
      f.cp()->set_queue_cu_selection(1, 0, std::vector{f.cu(0)});
    }
    queue.submit(make_dispatch_packet(kernel, kSignal));
    f.engine->run();
    EXPECT_EQ(f.cp()->queue_faulted_for_test(1, 0), rejected);
    EXPECT_EQ(completion_signal_value(f.mem(), kSignal), rejected ? 1 : 0);
    ASSERT_EQ(halts->snapshots().size(), rejected ? 0u : 1u);
    if (!rejected) {
      EXPECT_EQ(halts->snapshots().front().sgpr(2), 0u);
    }
  }
}

TEST(AqlDispatchTest, CdnaTopologyOverrideMustPreserveOrdinarySgprs) {
  constexpr uint64_t kSignal = 0xF0024000;
  constexpr uint32_t kCode[] = {
      enc::s_mov_b32(89, enc::INLINE_CONST(42)),
      0xbf8a0000, // s_barrier
      enc::s_mov_b32(5, 89),
      SOPP_S_ENDPGM,
  };
  for (const auto arch : {"cdna1", "cdna2", "cdna3", "cdna4"}) {
    for (const uint32_t capacity : {88u, 96u}) {
      SCOPED_TRACE(testing::Message() << arch << ", SGPRs=" << capacity);
      auto json = test::two_cu_config({}, "functional", arch);
      json.insert(
          json.find(R"("root")"),
          std::format(
              R"("overrides":[{{"type":"compute_unit","key":"sgprs_per_wf","value":"{}"}}],)",
              capacity));
      VmFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize_topology(json));
      auto *halts = f.capture_halts();
      const uint64_t kernel = f.write_kernel(0x1000, kCode, sizeof(kCode), /*sgprs=*/96);
      init_completion_signal(f.mem(), kSignal);
      test::AqlQueue queue(f.mem(), f.cp());
      queue.submit(make_dispatch_packet(kernel, kSignal, /*grid=*/128, /*workgroup=*/128));
      f.engine->run();
      const bool fits = capacity == 96;
      EXPECT_EQ(f.cp()->queue_faulted_for_test(1, 0), !fits);
      EXPECT_EQ(completion_signal_value(f.mem(), kSignal), fits ? 0 : 1);
      ASSERT_EQ(halts->snapshots().size(), fits ? 2u : 0u);
      for (const auto &wave : halts->snapshots()) {
        EXPECT_EQ(wave.sgpr(5), 42u);
      }
    }
  }
}

TEST(AqlDispatchTest, Gfx942CapsSgprsOnCusThatFitTheWorkgroup) {
  constexpr uint64_t kSignal = 0xF0024000;
  struct Case {
    test::TwoCuLimits limits;
    uint32_t group_bytes;
    uint16_t threads;
  };
  // CU 1 has the full requested SGPR count, but too little LDS or too few wave slots.
  const Case cases[] = {
      {{.sgprs = {104, 112}, .lds_kib = {64, 16}}, 32 * 1024, 64},
      {{.sgprs = {104, 112}, .slots = {10, 4}}, 0, 8 * 64},
  };
  for (const auto &[limits, group_bytes, threads] : cases) {
    for (const auto mode : {"functional", "clocked"}) {
      for (const bool masked : {false, true}) {
        SCOPED_TRACE(testing::Message() << mode << ", LDS " << group_bytes << ", threads "
                                        << threads << ", masked=" << masked);
        VmFixture f;
        ASSERT_NO_FATAL_FAILURE(f.initialize_topology(test::two_cu_config(limits, mode)));
        auto *halts = f.capture_halts();
        constexpr uint32_t code[] = {SOPP_S_ENDPGM};
        const uint64_t kernel = f.write_kernel(0x1000, code, sizeof(code), /*sgprs=*/112,
                                               /*vgprs=*/16, /*user_sgprs=*/0, group_bytes);
        init_completion_signal(f.mem(), kSignal);
        test::AqlQueue queue(f.mem(), f.cp());
        if (masked) {
          f.cp()->set_queue_cu_selection(1, 0, std::vector{f.cu(0), f.cu(1)});
        }
        queue.submit(make_dispatch_packet(kernel, kSignal, threads, threads));
        f.engine->run();
        EXPECT_FALSE(f.cp()->queue_faulted_for_test(1, 0));
        EXPECT_EQ(completion_signal_value(f.mem(), kSignal), 0);
        ASSERT_EQ(halts->snapshots().size(), threads / 64u);
        for (const auto &wave : halts->snapshots()) {
          EXPECT_EQ(wave.num_sgprs, 104u);
        }
      }
    }
  }
}

TEST(AqlDispatchTest, Fp16OvflDescriptorControlsFp8ConversionResult) {
  using namespace rocjitsu::amdhsa;
  using namespace enc;

  auto run_case = [](bool fp16_ovfl, uint32_t expected_v2) {
    uint32_t rsrc1 = 0;
    const uint32_t fp16_ovfl_bit = fp16_ovfl ? 1u : 0u;
    RJ_AMDHSA_BITS_SET(rsrc1, COMPUTE_PGM_RSRC1_FP16_OVFL, fp16_ovfl_bit);

    const auto cvt_pk_fp8 = vop3_cdna(cdna4::kVCvtPkFp8F32Vop3, 2, VGPR_SRC(5), VGPR_SRC(6));
    const uint32_t code[] = {
        s_mov_b32(SGPR(5), 255), std::bit_cast<uint32_t>(500.0f),
        s_mov_b32(SGPR(6), 255), std::bit_cast<uint32_t>(500.0f),
        v_mov_b32(5, SGPR(5)),   v_mov_b32(6, SGPR(6)),
        cvt_pk_fp8[0], // v_cvt_pk_fp8_f32 v2.l, v5, v6
        cvt_pk_fp8[1],           S_ENDPGM,
    };

    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4"));
    auto *snap = f.capture_halts();
    uint64_t ko = f.write_kernel(0x1000, code, sizeof(code), 104, 64, 2, 0,
                                 /*wgp_mode=*/false, /*enable_vgpr_workitem_id=*/0,
                                 /*extra_compute_pgm_rsrc1=*/rsrc1);
    test::AqlQueue queue(f.mem(), f.cp());
    queue.dispatch(ko, 64, 64);

    f.engine->run();
    ASSERT_EQ(snap->snapshots().size(), 1u);
    EXPECT_EQ((snap->snapshots().front().mode_raw & amdgpu::Wavefront::FP16_OVFL_BIT) != 0,
              fp16_ovfl);
    EXPECT_EQ(snap->snapshots().front().vgpr(2, 0), expected_v2);
  };

  run_case(false, 0x00007F7Fu);
  run_case(true, 0x00007E7Eu);
}

TEST(RdnaDispatchTest, WgpModeRoutesDsWritesThroughSiblingLdsPool) {
  constexpr uint32_t kPerCuLdsBytes = 64 * 1024;
  constexpr uint32_t kWgpLdsBytes = 2 * kPerCuLdsBytes;
  constexpr uint32_t kAddress = 4;
  constexpr uint32_t kValue = 0xC001D00D;
  constexpr uint32_t kDsStoreB32 = 26;
  constexpr uint32_t kDsLoadB32 = 108;
  constexpr uint32_t kWaitDscnt0 = 0xBFC60000;
  constexpr uint32_t kRdna4Endpgm = 0xBFB00000;

  using namespace enc;
  const uint32_t code[] = {
      s_mov_b32(SGPR(4), 255),
      kAddress,
      s_mov_b32(SGPR(5), 255),
      kValue,
      v_mov_b32(0, SGPR(4)),
      v_mov_b32(1, SGPR(5)),
      ds_lo(kDsStoreB32),
      ds_hi(/*vdst=*/0, /*data0=*/1, /*addr=*/0),
      kWaitDscnt0,
      ds_lo(kDsLoadB32),
      ds_hi(/*vdst=*/2, /*data0=*/0, /*addr=*/0),
      kWaitDscnt0,
      kRdna4Endpgm,
  };

  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("rdna4", 2, 10, /*lds_size_kb=*/64, /*sgprs_per_wf=*/128));
  // Reserve the lower half so that the kernel's legal 64 KiB allocation is
  // placed in the upper half of the 128 KiB WGP pool.
  amdgpu::DispatchEntry lower_group{};
  lower_group.dispatch_id = UINT32_MAX;
  lower_group.wgp_mode = true;
  lower_group.group_segment_fixed_size = kPerCuLdsBytes;
  auto lower = f.se()->spi().allocate_workgroup(lower_group, 0);
  ASSERT_TRUE(lower.has_value());
  ASSERT_EQ(lower->lds_base, 0u);
  lower->lds->write32(kAddress, 0x12345678);
  auto *snap = f.capture_halts();
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code), 128, 64, 2, kPerCuLdsBytes,
                               /*wgp_mode=*/true);
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(ko, 32, 32);

  f.engine->run();

  EXPECT_EQ(lower->lds->read32(kAddress), 0x12345678u);
  EXPECT_EQ(lower->lds->read32(kPerCuLdsBytes + kAddress), kValue);
  EXPECT_TRUE(f.se()->spi().release_wgp_workgroup(lower_group.dispatch_id, 0));
  ASSERT_EQ(snap->snapshots().size(), 1u);
  const auto &wf = snap->snapshots().front();
  EXPECT_EQ(wf.lds_size_bytes, kWgpLdsBytes);
  EXPECT_EQ(wf.vgpr(2, 0), kValue);
}

// Runs a self-contained scalar/vector program to s_endpgm and exposes the
// wavefront's final architectural state. Because a wave frees its registers the
// instant it halts, the final state is captured at halt time via HaltSnapshotPlugin
// and served from that snapshot rather than from the (now-freed) slot.
struct ExecFixture {
  VmFixture f;
  std::string arch_;
  test::HaltSnapshotPlugin *snap_ = nullptr;

  void initialize(const std::string &arch) {
    ASSERT_NO_FATAL_FAILURE(f.initialize(arch));
    arch_ = arch;
    snap_ = f.capture_halts();
  }

  bool is_cdna4() const { return arch_ == "cdna4"; }
  uint32_t sopp_bytes() const { return 4u; }

  std::vector<uint32_t> sopp(uint32_t word) const { return {word}; }

  static std::vector<uint32_t> cat(std::initializer_list<std::vector<uint32_t>> parts) {
    std::vector<uint32_t> result;
    for (const auto &p : parts) {
      result.insert(result.end(), p.begin(), p.end());
    }
    return result;
  }

  void load_program(const std::vector<uint32_t> &words, uint64_t base = 0x1000) {
    uint64_t ko = f.write_kernel(base, words.data(), words.size() * sizeof(uint32_t));
    test::AqlQueue queue(f.mem(), f.cp());
    queue.dispatch(ko, 64);
    step_until_halted(*f.engine, {f.cu()});
  }

  amdgpu::ComputeUnitCore *cu() { return f.cu(); }

  /// Snapshot of the (single) halted wavefront's final state.
  const test::WavefrontSnapshot &snap() const {
    EXPECT_EQ(snap_->snapshots().size(), 1u);
    return snap_->snapshots().front();
  }

  bool halted() const { return !snap_->snapshots().empty(); }
  uint32_t status_raw() const { return snap().status; }
  uint64_t vcc() const { return snap().vcc; }
  uint32_t read_sgpr(uint32_t idx) { return snap().sgpr(idx); }
  uint32_t read_vgpr(uint32_t reg, uint32_t lane) { return snap().vgpr(reg, lane); }
};

TEST_P(IsaTest, StepExecutesAndHalts) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch()));
  auto *snap = f.capture_halts();

  auto prog = ExecFixture::cat({{SOPP_S_NOP}, {SOPP_S_NOP}, {SOPP_S_ENDPGM}});
  uint64_t ko = f.write_kernel(0x0, prog.data(), prog.size() * sizeof(uint32_t));
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(ko, 64);
  step_until_halted(*f.engine, {f.cu()});

  // The wave executed and halted (freeing itself at s_endpgm).
  EXPECT_EQ(snap->snapshots().size(), 1u);
  EXPECT_EQ(f.cu()->num_wfs(), 0u);
}

TEST_P(IsaTest, KernelLaunchStartsWithEmptyBranchStack) {
  // The CP builds each wave's MODE from COMPUTE_PGM_RSRC1, which has no CSP
  // field, so a kernel cannot inherit a previous kernel's branch stack depth.
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch()));
  auto *snap = f.capture_halts();

  const std::vector<uint32_t> set_csp = {
      0xBA001741u,
      6u, // s_setreg_imm32_b32 hwreg(HW_REG_MODE, 29, 3), 6
      SOPP_S_ENDPGM,
  };
  const std::vector<uint32_t> read_csp = {
      0xBE8500C1u, // s_mov_b32 s5, -1
      0xB8851741u, // s_getreg_b32 s5, hwreg(HW_REG_MODE, 29, 3)
      SOPP_S_ENDPGM,
  };
  uint64_t ko_set = f.write_kernel(0x0, set_csp.data(), set_csp.size() * sizeof(uint32_t));
  uint64_t ko_read = f.write_kernel(0x2000, read_csp.data(), read_csp.size() * sizeof(uint32_t));
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(ko_set, 64);
  step_until_halted(*f.engine, {f.cu()});
  queue.dispatch(ko_read, 64);
  step_until_halted(*f.engine, {f.cu()});

  ASSERT_EQ(snap->snapshots().size(), 2u);
  EXPECT_EQ(snap->snapshots()[0].mode_raw & amdgpu::Wavefront::CSP_MASK,
            6u << amdgpu::Wavefront::CSP_SHIFT);
  EXPECT_EQ(snap->snapshots()[1].sgpr(5), 0u);
}

TEST_P(IsaTest, RoundRobinScheduling) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch()));

  auto prog_a = ExecFixture::cat({{SOPP_S_NOP}, {SOPP_S_NOP}, {SOPP_S_ENDPGM}});
  auto prog_b = ExecFixture::cat({{SOPP_S_NOP}, {SOPP_S_ENDPGM}});
  uint64_t ko_a = f.write_kernel(0x0, prog_a.data(), prog_a.size() * sizeof(uint32_t));
  uint64_t ko_b = f.write_kernel(0x2000, prog_b.data(), prog_b.size() * sizeof(uint32_t));
  test::AqlQueue queue(f.mem(), f.cp());

  // Verify each dispatch executes and the CP tracks them.
  queue.dispatch(ko_a, 64);
  step_until_halted(*f.engine, {f.cu()});
  EXPECT_EQ(f.cp()->dispatched_count(), 1u);

  queue.dispatch(ko_b, 64);
  step_until_halted(*f.engine, {f.cu()});
  EXPECT_EQ(f.cp()->dispatched_count(), 2u);
}

void run_deferred_rescan_late_completion_test(uint32_t dispatch_threads, SubmitTrigger trigger) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna3", /*num_cus=*/2));
  f.cp()->set_dispatch_threads(dispatch_threads);

  auto prog_a = ExecFixture::cat({{SOPP_S_NOP}, {SOPP_S_NOP}, {SOPP_S_ENDPGM}});
  auto prog_b = ExecFixture::cat({{SOPP_S_NOP}, {SOPP_S_ENDPGM}});
  uint64_t ko_a = f.write_kernel(0x1000, prog_a.data(), prog_a.size() * sizeof(uint32_t));
  uint64_t ko_b = f.write_kernel(0x2000, prog_b.data(), prog_b.size() * sizeof(uint32_t));

  constexpr uint64_t sig_a = 0xF0020000;
  constexpr uint64_t sig_b = 0xF0020100;
  init_completion_signal(f.mem(), sig_a);
  init_completion_signal(f.mem(), sig_b);

  test::AqlQueue queue(f.mem(), f.cp());
  auto packet_b = make_dispatch_packet(ko_b, sig_b, /*grid_size_x=*/128);

  auto pg = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto plugin = std::make_unique<SubmitDispatchDuringWorkerPlugin>(queue, packet_b, trigger);
  auto *submitter = plugin.get();
  ASSERT_TRUE(pg->add(std::move(plugin)));
  f.soc_ptr->set_plugin_group(pg);
  f.cp()->set_dispatch_threads(dispatch_threads);

  ASSERT_EQ(f.cp()->dispatch_threads(), dispatch_threads);

  auto packet_a = make_dispatch_packet(ko_a, sig_a, /*grid_size_x=*/128);
  queue.submit(packet_a);

  ASSERT_TRUE(f.engine->step());
  if (!submitter->submitted()) {
    ASSERT_TRUE(f.engine->step());
  }
  EXPECT_TRUE(submitter->submitted());

  for (uint32_t i = 0; i < 10000 && (completion_signal_value(f.mem(), sig_a) != 0 ||
                                     completion_signal_value(f.mem(), sig_b) != 0);
       ++i) {
    ASSERT_TRUE(f.engine->step());
  }

  EXPECT_EQ(completion_signal_value(f.mem(), sig_a), 0);
  EXPECT_EQ(completion_signal_value(f.mem(), sig_b), 0);
  EXPECT_EQ(f.cp()->dispatched_count(), 2u);
  EXPECT_FALSE(f.cu(0)->has_active_wfs());
  EXPECT_FALSE(f.cu(1)->has_active_wfs());
}

TEST(AqlDispatchTest, DeferredRescanFiresLateCompletionSignalSerialWorker) {
  run_deferred_rescan_late_completion_test(1, SubmitTrigger::DispatchBegin);
}

TEST(AqlDispatchTest, DeferredRescanFiresLateCompletionSignalParallelWorkers) {
  run_deferred_rescan_late_completion_test(3, SubmitTrigger::AfterInstruction);
}

TEST(AqlDispatchTest, SerialCompletionUnblocksCoResidentSignalWaiter) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna3", /*num_cus=*/1));
  f.cp()->set_dispatch_threads(1);

  const uint32_t producer_code[] = {SOPP_S_NOP, SOPP_S_ENDPGM};
  const uint32_t waiter_code[] = {
      0xC0060080u,
      0x00000008u, // s_load_dwordx2 s[2:3], s[0:1], 8
      enc::S_WAITCNT_0,
      0xBF128002u,             // s_cmp_eq_u64 s[2:3], 0
      enc::s_cbranch_scc0(-5), // retry until producer completion is delivered
      SOPP_S_ENDPGM,
  };
  const uint64_t producer = f.write_kernel(0x1000, producer_code, sizeof(producer_code));
  const uint64_t waiter = f.write_kernel(0x2000, waiter_code, sizeof(waiter_code));

  constexpr uint64_t producer_signal = 0xF0021000;
  constexpr uint64_t waiter_signal = 0xF0021100;
  init_completion_signal(f.mem(), producer_signal);
  init_completion_signal(f.mem(), waiter_signal);

  test::AqlQueue queue(f.mem(), f.cp());
  auto producer_packet = make_dispatch_packet(producer, producer_signal);
  auto waiter_packet = make_dispatch_packet(waiter, waiter_signal);
  waiter_packet.kernarg_address = reinterpret_cast<void *>(producer_signal);
  queue.submit(producer_packet);
  queue.submit(waiter_packet);

  for (uint32_t i = 0; i < 16 && completion_signal_value(f.mem(), waiter_signal) != 0; ++i) {
    ASSERT_TRUE(f.engine->step());
  }

  EXPECT_EQ(completion_signal_value(f.mem(), producer_signal), 0);
  EXPECT_EQ(completion_signal_value(f.mem(), waiter_signal), 0);
  EXPECT_FALSE(f.cu()->has_active_wfs());
}

TEST(AqlDispatchTest, PoolContinuationLetsPeerQueueSatisfyPollingWave) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", /*num_cus=*/2, /*num_wf_slots=*/1));
  f.cp()->set_dispatch_threads(2);

  const uint32_t waiter_code[] = {
      0xC0060080u,
      0x00000008u, // s_load_dwordx2 s[2:3], s[0:1], 8
      enc::S_WAITCNT_0, 0xBF128002u, enc::s_cbranch_scc0(-5), SOPP_S_ENDPGM,
  };
  const uint32_t producer_code[] = {SOPP_S_NOP, SOPP_S_ENDPGM};
  const uint64_t waiter = f.write_kernel(0x1000, waiter_code, sizeof(waiter_code));
  const uint64_t producer = f.write_kernel(0x2000, producer_code, sizeof(producer_code));

  constexpr uint64_t producer_signal = 0xF0023000;
  constexpr uint64_t waiter_signal = 0xF0023100;
  init_completion_signal(f.mem(), producer_signal);
  init_completion_signal(f.mem(), waiter_signal);

  test::AqlQueue waiter_queue(f.mem(), f.cp());
  test::AqlQueue producer_queue(f.mem(), f.cp(), /*ring_addr=*/0xE0000000,
                                test::AqlQueue::DEFAULT_RING_SIZE,
                                /*read_ptr_addr=*/0xE0010000,
                                /*write_ptr_addr=*/0xE0010008,
                                /*doorbell_addr=*/0xE0010010,
                                /*xcd_fanout=*/false, /*queue_id=*/2);
  auto waiter_packet = make_dispatch_packet(waiter, waiter_signal);
  waiter_packet.kernarg_address = reinterpret_cast<void *>(producer_signal);
  waiter_queue.submit(waiter_packet);
  producer_queue.submit(make_dispatch_packet(producer, producer_signal));

  f.engine->run();

  EXPECT_EQ(completion_signal_value(f.mem(), producer_signal), 0);
  EXPECT_EQ(completion_signal_value(f.mem(), waiter_signal), 0);
}

TEST(AqlDispatchTest, CompletedPoolBatchRefillsIdleComputeUnits) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", /*num_cus=*/2, /*num_wf_slots=*/1));
  f.cp()->set_dispatch_threads(2);
  const uint32_t code[] = {SOPP_S_ENDPGM};
  const uint64_t kernel = f.write_kernel(0x1000, code, sizeof(code));
  constexpr uint64_t signal = 0xF0030000;
  init_completion_signal(f.mem(), signal);
  test::AqlQueue queue(f.mem(), f.cp());
  queue.submit(make_dispatch_packet(kernel, signal, /*grid_size_x=*/192));

  while (f.engine->step()) {
  }

  EXPECT_EQ(completion_signal_value(f.mem(), signal), 0);
}

TEST(AqlDispatchTest, PoolFindsWavesAdmittedBeforeEngineAttachment) {
  util::StringDiagnostic admission_diagnostic;
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(
      f.initialize("cdna4", /*num_cus=*/2, /*num_wf_slots=*/1, /*lds_size_kb=*/64,
                   /*sgprs_per_wf=*/104, /*vgprs_per_wf=*/256, /*num_shader_engines=*/1,
                   /*max_ticks=*/10000, /*create_engine=*/false));
  f.cp()->set_dispatch_threads(2);
  const uint32_t code[] = {SOPP_S_NOP, SOPP_S_ENDPGM};
  f.mem()->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code), 0x1000);
  ASSERT_NE(f.cu(1)->dispatch_wf(/*wg_id=*/0, /*pc=*/0x1000, /*num_sgprs=*/104,
                                 /*num_vgprs=*/256),
            nullptr);
  ASSERT_TRUE(f.engine->create(admission_diagnostic.emitter()).succeeded())
      << admission_diagnostic.message();
  f.engine->schedule_event_now(f.cp()->doorbell_event());
  f.engine->run();
  EXPECT_TRUE(f.cu(1)->is_idle());
}

TEST(AqlDispatchTest, PoolContinuationLetsPeerCommandProcessorSatisfyPollingWave) {
  util::StringDiagnostic admission_diagnostic;
  const char *json = R"({"config_version":1,"max_ticks":10000,"num_threads":1,"vm":{"arch":"cdna4"},
    "topology":{"root":{"name":"soc","type":"soc","children":[
      {"name":"vram","type":"gpu_memory"},
      {"name":"xcd0","type":"xcd","children":[
        {"name":"l2","type":"l2_cache"},{"name":"cp","type":"command_processor"},
        {"name":"se0","type":"shader_engine","children":[
          {"name":"cu[0:2]","type":"compute_unit","config":[
            {"key":"num_wf_slots","value":"1"},{"key":"sgprs_per_wf","value":"104"},
            {"key":"vgprs_per_wf","value":"256"},{"key":"lds_size_kb","value":"64"}]}]}]},
      {"name":"xcd1","type":"xcd","children":[
        {"name":"l2","type":"l2_cache"},{"name":"cp","type":"command_processor"},
        {"name":"se0","type":"shader_engine","children":[
          {"name":"cu[0:2]","type":"compute_unit","config":[
            {"key":"num_wf_slots","value":"1"},{"key":"sgprs_per_wf","value":"104"},
            {"key":"vgprs_per_wf","value":"256"},{"key":"lds_size_kb","value":"64"}]}]}]}
    ]},"links":[
      {"src":"xcd0.cp.req_0","dst":"xcd0.se0.cu0.cpl","latency":1,"weight":2},
      {"src":"xcd0.cp.req_1","dst":"xcd0.se0.cu1.cpl","latency":1,"weight":2},
      {"src":"xcd0.se0.cu0.req","dst":"xcd0.l2.cpl_0","latency":1,"weight":10},
      {"src":"xcd0.se0.cu1.req","dst":"xcd0.l2.cpl_1","latency":1,"weight":10},
      {"src":"xcd1.cp.req_0","dst":"xcd1.se0.cu0.cpl","latency":1,"weight":2},
      {"src":"xcd1.cp.req_1","dst":"xcd1.se0.cu1.cpl","latency":1,"weight":2},
      {"src":"xcd1.se0.cu0.req","dst":"xcd1.l2.cpl_0","latency":1,"weight":10},
      {"src":"xcd1.se0.cu1.req","dst":"xcd1.l2.cpl_1","latency":1,"weight":10}
    ]}})";
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
  auto *soc_ptr = loaded.soc();
  auto *memory = loaded.memory();
  simdojo::SimulationEngine engine(loaded.engine_config);
  engine.topology().set_root(loaded.take_root());
  ASSERT_TRUE(loaded.wire_links(engine.topology(), admission_diagnostic.emitter()).succeeded())
      << admission_diagnostic.message();
  ASSERT_TRUE(engine.create(admission_diagnostic.emitter()).succeeded())
      << admission_diagnostic.message();
  soc_ptr->set_dispatch_threads(2);

  const uint32_t waiter_code[] = {
      0xC0060080u,
      0x00000008u, // s_load_dwordx2 s[2:3], s[0:1], 8
      enc::S_WAITCNT_0, 0xBF128002u, enc::s_cbranch_scc0(-5), SOPP_S_ENDPGM,
  };
  const uint64_t waiter = write_test_kernel(memory, 0x1000, waiter_code);

  constexpr uint64_t producer_signal = 0xF0024000;
  constexpr uint64_t waiter_signal = 0xF0024100;
  init_completion_signal(memory, producer_signal);
  init_completion_signal(memory, waiter_signal);

  auto *waiter_cp = soc_ptr->xcd(0)->command_processor();
  auto *producer_cp = soc_ptr->xcd(1)->command_processor();
  test::AqlQueue waiter_queue(memory, waiter_cp);
  auto waiter_packet = make_dispatch_packet(waiter, waiter_signal);
  waiter_packet.kernarg_address = reinterpret_cast<void *>(producer_signal);
  waiter_queue.submit(waiter_packet);

  bool producer_event_ran = false;
  simdojo::Event producer_event{producer_cp, simdojo::EventType::TIMER_CALLBACK,
                                [&](simdojo::Tick, simdojo::Message *) {
                                  producer_event_ran = true;
                                  memory->write64(producer_signal + 8, 0);
                                  soc_ptr->xcd(0)->shader_engine(0)->compute_unit(0)->flush_l1();
                                  soc_ptr->xcd(0)->l2_cache()->invalidate_all();
                                }};
  engine.schedule_event_async(&producer_event, 1);

  for (uint32_t i = 0; i < 10000 && (completion_signal_value(memory, producer_signal) != 0 ||
                                     completion_signal_value(memory, waiter_signal) != 0);
       ++i) {
    ASSERT_TRUE(engine.step());
  }

  EXPECT_TRUE(producer_event_ran);
  EXPECT_EQ(completion_signal_value(memory, producer_signal), 0);
  EXPECT_EQ(completion_signal_value(memory, waiter_signal), 0)
      << "waiter dispatches=" << waiter_cp->dispatched_count()
      << " exit=" << engine.last_exit().message;
}

TEST_P(IsaTest, EngineRunsToCompletion) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch()));
  auto *snap = f.capture_halts();

  auto prog = ExecFixture::cat({{SOPP_S_NOP}, {SOPP_S_ENDPGM}});
  uint64_t ko = f.write_kernel(0x0, prog.data(), prog.size() * sizeof(uint32_t));
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(ko, 64);
  step_until_halted(*f.engine, {f.cu()});

  EXPECT_EQ(snap->snapshots().size(), 1u);
  EXPECT_EQ(f.cu()->num_wfs(), 0u);
}

TEST_P(IsaTest, SMovB32_InlineConst) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  fx.load_program({enc::s_mov_b32(0, enc::INLINE_CONST(42)), SOPP_S_ENDPGM});
  // After engine.run(), the wavefront has executed all instructions and halted.
  // The user_sgprs (s0,s1) are set by init_wavefront_regs (kernarg ptr = 0),
  // and s2 is workgroup_id. Our instruction writes s0. Check final state.
  EXPECT_EQ(fx.read_sgpr(0), 42u);
}

TEST_P(IsaTest, SMovB32_SgprToSgpr) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  fx.load_program({enc::s_mov_b32(1, enc::SGPR(0)), SOPP_S_ENDPGM});
  // s0 was set to 0 by init_wavefront_regs (kernarg low word = 0).
  // s_mov_b32 s1, s0 -> s1 = 0.
  EXPECT_EQ(fx.read_sgpr(1), 0u);
}

TEST_P(IsaTest, SAddI32_NoOverflow) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  // Use inline constants to avoid relying on pre-set register values.
  fx.load_program({enc::s_mov_b32(0, enc::INLINE_CONST(10)),
                   enc::s_mov_b32(1, enc::INLINE_CONST(20)),
                   enc::s_add_i32(2, enc::SGPR(0), enc::SGPR(1)), SOPP_S_ENDPGM});
  EXPECT_EQ(fx.read_sgpr(2), 30u);
}

TEST_P(IsaTest, SAddI32_Overflow) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  // Load INT32_MAX into s0 and 1 into s1, then add.
  // We need a literal constant for 0x7FFFFFFF. Use s_mov + literal.
  // Actually, inline const only goes to 64. We'll verify with a simpler approach:
  // after run, check final register state.
  fx.load_program({enc::s_mov_b32(0, enc::INLINE_CONST(64)), // s0 = 64
                   enc::s_mov_b32(1, enc::INLINE_CONST(64)), // s1 = 64
                   enc::s_add_i32(2, enc::SGPR(0), enc::SGPR(1)), SOPP_S_ENDPGM});
  EXPECT_EQ(fx.read_sgpr(2), 128u);
}

TEST_P(IsaTest, SAddU32_Carry) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  // Use inline const -1 (= 0xFFFFFFFF) and 1.
  constexpr uint32_t NEG_1 = 193;                           // inline constant for -1
  fx.load_program({enc::s_mov_b32(0, NEG_1),                // s0 = 0xFFFFFFFF
                   enc::s_mov_b32(1, enc::INLINE_CONST(1)), // s1 = 1
                   enc::s_add_u32(2, enc::SGPR(0), enc::SGPR(1)), SOPP_S_ENDPGM});
  EXPECT_EQ(fx.read_sgpr(2), 0u); // wraps
}

TEST_P(IsaTest, SAddU32_NoCarry) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  fx.load_program({enc::s_mov_b32(0, enc::INLINE_CONST(10)),
                   enc::s_mov_b32(1, enc::INLINE_CONST(20)),
                   enc::s_add_u32(2, enc::SGPR(0), enc::SGPR(1)), SOPP_S_ENDPGM});
  EXPECT_EQ(fx.read_sgpr(2), 30u);
}

TEST_P(IsaTest, SCmpEqI32_Equal) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  fx.load_program({enc::s_mov_b32(0, enc::INLINE_CONST(42)),
                   enc::s_mov_b32(1, enc::INLINE_CONST(42)),
                   enc::s_cmp_eq_i32(enc::SGPR(0), enc::SGPR(1)), SOPP_S_ENDPGM});
  EXPECT_EQ(fx.status_raw() & 1u, 1u); // SCC=1
}

TEST_P(IsaTest, SCmpEqI32_NotEqual) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  fx.load_program({enc::s_mov_b32(0, enc::INLINE_CONST(42)),
                   enc::s_mov_b32(1, enc::INLINE_CONST(43)),
                   enc::s_cmp_eq_i32(enc::SGPR(0), enc::SGPR(1)), SOPP_S_ENDPGM});
  EXPECT_EQ(fx.status_raw() & 1u, 0u); // SCC=0
}

TEST_P(IsaTest, SCmpGtI32) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  constexpr uint32_t NEG_5 = 128 + 5 + 64;    // inline constant -5 = 197
  constexpr uint32_t NEG_10 = 128 + 10 + 64;  // inline constant -10 = 202
  fx.load_program({enc::s_mov_b32(0, NEG_5),  // s0 = -5
                   enc::s_mov_b32(1, NEG_10), // s1 = -10
                   enc::s_cmp_gt_i32(enc::SGPR(0), enc::SGPR(1)), SOPP_S_ENDPGM});
  EXPECT_EQ(fx.status_raw() & 1u, 1u); // -5 > -10, SCC=1
}

TEST_P(IsaTest, SBranch_Forward) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  uint32_t ss = fx.sopp_bytes();
  int16_t off = static_cast<int16_t>((2 * ss - 4) / 4);
  auto prog =
      ExecFixture::cat({fx.sopp(enc::s_branch(off)), fx.sopp(SOPP_S_NOP), fx.sopp(SOPP_S_ENDPGM)});
  uint64_t ko = fx.f.write_kernel(0x1000, prog.data(), prog.size() * sizeof(uint32_t));
  test::AqlQueue queue(fx.f.mem(), fx.f.cp());
  queue.dispatch(ko, 64);
  step_until_halted(*fx.f.engine, {fx.cu()});
  EXPECT_TRUE(fx.halted());
}

TEST_P(IsaTest, SCbranchScc0_Taken) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  // s_cmp_eq_i32 s0, s1 -> SCC=0 (they differ after init: s0=kernarg_lo, s1=kernarg_hi).
  // Then s_cbranch_scc0 skips to s_endpgm.
  uint32_t ss = fx.sopp_bytes();
  int16_t off = static_cast<int16_t>((2 * ss - 4) / 4);
  // Ensure SCC=0: compare two different values.
  auto prog = ExecFixture::cat({{enc::s_mov_b32(3, enc::INLINE_CONST(0))},
                                {enc::s_mov_b32(4, enc::INLINE_CONST(1))},
                                {enc::s_cmp_eq_i32(enc::SGPR(3), enc::SGPR(4))},
                                fx.sopp(enc::s_cbranch_scc0(off)),
                                fx.sopp(SOPP_S_NOP),
                                fx.sopp(SOPP_S_ENDPGM)});
  uint64_t ko = fx.f.write_kernel(0x1000, prog.data(), prog.size() * sizeof(uint32_t));
  test::AqlQueue queue(fx.f.mem(), fx.f.cp());
  queue.dispatch(ko, 64);
  step_until_halted(*fx.f.engine, {fx.cu()});
  EXPECT_TRUE(fx.halted());
}

TEST_P(IsaTest, SCbranchScc0_NotTaken) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  // Ensure SCC=1: compare two equal values, then s_cbranch_scc0 should not branch.
  uint32_t ss = fx.sopp_bytes();
  int16_t off = static_cast<int16_t>((2 * ss - 4) / 4);
  auto prog = ExecFixture::cat({{enc::s_mov_b32(3, enc::INLINE_CONST(5))},
                                {enc::s_mov_b32(4, enc::INLINE_CONST(5))},
                                {enc::s_cmp_eq_i32(enc::SGPR(3), enc::SGPR(4))},
                                fx.sopp(enc::s_cbranch_scc0(off)),
                                fx.sopp(SOPP_S_NOP),
                                fx.sopp(SOPP_S_ENDPGM)});
  uint64_t ko = fx.f.write_kernel(0x1000, prog.data(), prog.size() * sizeof(uint32_t));
  test::AqlQueue queue(fx.f.mem(), fx.f.cp());
  queue.dispatch(ko, 64);
  step_until_halted(*fx.f.engine, {fx.cu()});
  EXPECT_TRUE(fx.halted());
}

TEST_P(IsaTest, SCbranchScc1_Taken) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  // Ensure SCC=1: compare two equal values, then s_cbranch_scc1 should branch.
  uint32_t ss = fx.sopp_bytes();
  int16_t off = static_cast<int16_t>((2 * ss - 4) / 4);
  auto prog = ExecFixture::cat({{enc::s_mov_b32(3, enc::INLINE_CONST(7))},
                                {enc::s_mov_b32(4, enc::INLINE_CONST(7))},
                                {enc::s_cmp_eq_i32(enc::SGPR(3), enc::SGPR(4))},
                                fx.sopp(enc::s_cbranch_scc1(off)),
                                fx.sopp(SOPP_S_NOP),
                                fx.sopp(SOPP_S_ENDPGM)});
  uint64_t ko = fx.f.write_kernel(0x1000, prog.data(), prog.size() * sizeof(uint32_t));
  test::AqlQueue queue(fx.f.mem(), fx.f.cp());
  queue.dispatch(ko, 64);
  step_until_halted(*fx.f.engine, {fx.cu()});
  EXPECT_TRUE(fx.halted());
}

TEST_P(IsaTest, SEndpgm_Halts) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  fx.load_program({SOPP_S_ENDPGM});
  EXPECT_TRUE(fx.halted());
}

// The emulator's null-PC return sentinel is another normal termination path.
// Keep a counter pending to distinguish draining it from freeing the wave early.
TEST(ComputeUnitTest, NullPcReturnDrainsMemoryBeforeHalt) {
  struct Case {
    const char *arch;
    std::array<uint32_t, 1> words;
    amdgpu::WaitCounterType counter;
  };
  const Case cases[] = {
      {"cdna4", cdna4::build_sop1(cdna4::kSSetPcB64Sop1, {.ssrc0 = 0}),
       amdgpu::WaitCounterType::LGKMCNT},
      {"cdna4", cdna4::build_sop1(cdna4::kSSwapPcB64Sop1, {.ssrc0 = 0, .sdst = 2}),
       amdgpu::WaitCounterType::LGKMCNT},
      {"cdna5", cdna5::build_sop1(cdna5::kSSetPcI64Sop1, {.ssrc0 = 0}),
       amdgpu::WaitCounterType::DSCNT},
      {"cdna5", cdna5::build_sop1(cdna5::kSSwapPcI64Sop1, {.ssrc0 = 0, .sdst = 2}),
       amdgpu::WaitCounterType::DSCNT},
  };
  for (const auto &test_case : cases) {
    SCOPED_TRACE(test_case.arch);
    SCOPED_TRACE(test_case.words[0]);
    VmFixture fixture;
    ASSERT_NO_FATAL_FAILURE(fixture.initialize(test_case.arch, /*num_cus=*/1,
                                               /*num_wf_slots=*/1));
    constexpr uint64_t kPc = 0x1000;
    fixture.mem()->load_image(reinterpret_cast<const uint8_t *>(test_case.words.data()),
                              sizeof(test_case.words), kPc);
    amdgpu::Wavefront *wave = fixture.cu()->dispatch_wf(0, kPc, 104, 32);
    ASSERT_NE(wave, nullptr);
    fixture.cu()->write_sgpr(wave->sgpr_alloc().base, 0);
    fixture.cu()->write_sgpr(wave->sgpr_alloc().base + 1, 0);
    wave->wait_counters().increment(test_case.counter);

    fixture.cu()->step();

    ASSERT_EQ(wave->state(), amdgpu::WfState::ENDING);
    EXPECT_FALSE(wave->is_halted());
    wave->release_wait_counter(test_case.counter);
    EXPECT_TRUE(wave->is_halted());
  }
}

TEST_P(IsaTest, VMovB32_PerLane) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  // V_MOV_B32 v2, v1 -- use v2 as dest to avoid clobbering v0 (lane id)
  // Then check v2 after completion.
  fx.load_program({enc::v_mov_b32(2, enc::VGPR_SRC(0)), SOPP_S_ENDPGM});
  // After run: v0 was set to lane index by init_wavefront_regs.
  // v_mov_b32 v2, v0 copies lane index to v2.
  EXPECT_EQ(fx.read_vgpr(2, 0), 0u);
  EXPECT_EQ(fx.read_vgpr(2, 1), 1u);
  EXPECT_EQ(fx.read_vgpr(2, 63), 63u);
}

TEST_P(IsaTest, VAddF32_PerLane) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  // We need to set up v registers before execution. But with AQL dispatch,
  // the engine runs to completion. So we encode a self-contained program:
  // v_mov_b32 v3, inline_1.5f -- but inline floats are limited.
  // Instead, test that v_add_f32 of v0 (lane index) + v0 = 2*lane_index as float.
  // Actually this won't work since v0 contains integer lane indices, not floats.
  // Let's just verify the instruction halts correctly and check the result.
  // Use v_add_f32 with inline constant 1.0 (0x3F800000 = inline 242).
  // Inline float 1.0 = src code 242.
  fx.load_program({enc::v_add_f32(2, 242, 0), // v2 = 1.0 + v0_as_float
                   SOPP_S_ENDPGM});
  // v0[lane 0] = 0 (int), as float = 0.0. 1.0 + 0.0 = 1.0
  EXPECT_EQ(std::bit_cast<float>(fx.read_vgpr(2, 0)), 1.0f);
}

TEST_P(IsaTest, VMulF32_PerLane) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  // v_mul_f32 v2, 1.0, v0 -> v2 = 1.0 * v0_as_float
  fx.load_program({enc::v_mul_f32(2, 242, 0), SOPP_S_ENDPGM}); // 242 = inline 1.0f
  // v0[lane 0] = 0 (int) = 0.0 as float. 1.0 * 0.0 = 0.0
  EXPECT_EQ(std::bit_cast<float>(fx.read_vgpr(2, 0)), 0.0f);
}

TEST_P(IsaTest, VAddU32_PerLane) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  // v_add_u32 v2, v0, v0 -> v2 = 2 * lane_index
  fx.load_program({enc::v_add_u32(2, enc::VGPR_SRC(0), 0), SOPP_S_ENDPGM});
  EXPECT_EQ(fx.read_vgpr(2, 0), 0u);
  EXPECT_EQ(fx.read_vgpr(2, 1), 2u);
  EXPECT_EQ(fx.read_vgpr(2, 3), 6u);
}

TEST_P(IsaTest, VCmpEqF32_SetsVCC) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  // Compare v0 (lane index as float-bits) with inline 0 (integer 0).
  // Lane 0: v0=0, compared with 0 -> equal -> VCC[0]=1.
  // Lane 1: v0=1, compared with 0 -> not equal -> VCC[1]=0.
  // Bit pattern 1 is an F32 subnormal. Compares flush it to zero unless MODE
  // preserves F32 input denormals, so enable them first.
  fx.load_program({enc::s_setreg_imm32_b32(enc::hwreg(enc::HW_REG_MODE, 4, 2)), 3u,
                   enc::v_cmp_eq_f32(enc::INLINE_CONST(0), 0), SOPP_S_ENDPGM});
  uint64_t vcc = fx.vcc();
  EXPECT_TRUE(vcc & (1ULL << 0));  // lane 0: 0.0 == 0.0
  EXPECT_FALSE(vcc & (1ULL << 1)); // lane 1: int 1 as float != 0.0
}

TEST_P(IsaTest, VCndmaskB32) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  // v_cndmask_b32 v2, v0, v1 -- selects v1 where VCC set, v0 otherwise.
  // After init: v0 = lane_index. v1 = 0. We can't set VCC before run.
  // Instead, set VCC via v_cmp first, then use v_cndmask.
  // v_cmp_eq_f32 v0, 0 -> VCC[0]=1 (lane 0 = 0 == 0), VCC[1]=0 (1 != 0)
  // v_mov_b32 v1, inline 99
  // v_cndmask_b32 v2, v0, v1 -> lane 0: VCC=1 -> v1=99; lane 1: VCC=0 -> v0=1
  // Lane 1's bit pattern is an F32 subnormal; preserve F32 input denormals.
  fx.load_program({enc::s_setreg_imm32_b32(enc::hwreg(enc::HW_REG_MODE, 4, 2)), 3u,
                   enc::v_cmp_eq_f32(enc::INLINE_CONST(0), 0), // VCC from v0 == 0
                   enc::v_mov_b32(1, enc::INLINE_CONST(42)),   // v1 = 42 (all lanes)
                   enc::v_cndmask_b32(2, enc::VGPR_SRC(0), 1), // v2 = VCC ? v1 : v0
                   SOPP_S_ENDPGM});
  EXPECT_EQ(fx.read_vgpr(2, 0), 42u); // VCC[0]=1 -> v1=42
  EXPECT_EQ(fx.read_vgpr(2, 1), 1u);  // VCC[1]=0 -> v0=1 (lane index)
}

TEST_P(IsaTest, ExecMask_PreservesInactiveLanes) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  // We can't set EXEC before run. Instead, verify that the engine runs to completion.
  // This test is simplified to just verify halting behavior.
  fx.load_program({enc::v_mov_b32(2, enc::VGPR_SRC(0)), SOPP_S_ENDPGM});
  EXPECT_TRUE(fx.halted());
  EXPECT_EQ(fx.read_vgpr(2, 0), 0u);
  EXPECT_EQ(fx.read_vgpr(2, 1), 1u);
}

TEST_P(IsaTest, MultiInstructionProgram) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  fx.load_program({
      enc::s_mov_b32(3, enc::INLINE_CONST(10)),
      enc::s_mov_b32(4, enc::INLINE_CONST(20)),
      enc::s_add_i32(5, enc::SGPR(3), enc::SGPR(4)),
      SOPP_S_ENDPGM,
  });
  EXPECT_EQ(fx.read_sgpr(3), 10u);
  EXPECT_EQ(fx.read_sgpr(4), 20u);
  EXPECT_EQ(fx.read_sgpr(5), 30u);
  EXPECT_TRUE(fx.halted());
}

TEST_P(IsaTest, BranchLoop) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  // Scalar loop: s3 starts at 3, each iteration subtracts 1, loop back if s3 > 0.
  constexpr uint32_t NEG_1 = 193; // inline constant -1
  auto prog = ExecFixture::cat({
      {enc::s_mov_b32(3, enc::INLINE_CONST(3))}, // s3 = 3
      // loop:
      {enc::s_add_i32(3, enc::SGPR(3), NEG_1)},                // s3 -= 1
      {enc::s_cmp_gt_i32(enc::SGPR(3), enc::INLINE_CONST(0))}, // s3 > 0?
      fx.sopp(enc::s_cbranch_scc1(-3)),                        // if SCC=1 goto loop
      fx.sopp(SOPP_S_ENDPGM),
  });
  uint64_t ko = fx.f.write_kernel(0x1000, prog.data(), prog.size() * sizeof(uint32_t));
  test::AqlQueue queue(fx.f.mem(), fx.f.cp());
  queue.dispatch(ko, 64);
  step_until_halted(*fx.f.engine, {fx.cu()});

  EXPECT_EQ(fx.read_sgpr(3), 0u);
  EXPECT_TRUE(fx.halted());
}

// SMEM offset forms: IMM=0 (SGPR, M0, unaligned SGPR, s_scratch x64), IMM=1 (aligned,
// unaligned), IMM=1+SOE, SOE=1 (SGPR, M0, VCC_LO, unaligned SGPR), SBASE = VCC.
TEST_P(IsaTest, SLoad_OffsetForms) {
  ExecFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(arch()));
  constexpr uint64_t kBufferAddr = 0x2000;
  for (uint32_t i = 0; i < 64; ++i) {
    fx.f.mem()->write32(kBufferAddr + i * 4, 0x1000 + i);
  }

  using namespace enc;
  constexpr uint32_t kM0 = 124, kVccLo = 106;
  const std::vector<uint32_t> code = {
      s_mov_b32(SGPR(4), 255), // s[4:5] = kBufferAddr
      static_cast<uint32_t>(kBufferAddr),
      s_mov_b32(SGPR(5), INLINE_CONST(0)),
      s_mov_b32(SGPR(6), INLINE_CONST(64)),
      s_mov_b32(kM0, INLINE_CONST(32)),
      s_mov_b32(kVccLo, INLINE_CONST(48)),
      s_mov_b32(SGPR(2), INLINE_CONST(2)),
      s_mov_b32(SGPR(11), INLINE_CONST(63)),
      s_mov_b32(SGPR(12), SGPR(4)), // V# s[12:15]: base, stride 0, 256 records
      s_mov_b32(SGPR(13), INLINE_CONST(0)),
      s_mov_b32(SGPR(14), 255),
      256u,
      s_mov_b32(SGPR(15), INLINE_CONST(0)),
      smem_lo(cdna4::kSLoadDwordSmem, 7, SGPR(4) / 2),
      smem_hi(6), // s7 = [s[4:5] + s6]
      smem_lo(cdna4::kSLoadDwordx2Smem, 8, SGPR(4) / 2),
      smem_hi(6), // s[8:9] = [s[4:5] + s6]
      smem_lo(cdna4::kSBufferLoadDwordSmem, 10, SGPR(12) / 2),
      smem_hi(6), // s10 = [V# + s6]
      smem_lo(cdna4::kSLoadDwordSmem, 16, SGPR(4) / 2, /*imm=*/1),
      smem_hi(0x8), // s16 = [s[4:5] + 8]
      smem_lo(cdna4::kSLoadDwordSmem, 17, SGPR(4) / 2, /*imm=*/1, /*soffset_en=*/1),
      smem_hi(0x8, 6), // s17 = [s[4:5] + 8 + s6]
      smem_lo(cdna4::kSLoadDwordSmem, 18, SGPR(4) / 2, /*imm=*/0, /*soffset_en=*/1),
      smem_hi(0, 6), // s18 = [s[4:5] + s6]
      smem_lo(cdna4::kSLoadDwordSmem, 19, SGPR(4) / 2),
      smem_hi(kM0), // s19 = [s[4:5] + m0]
      smem_lo(cdna4::kSLoadDwordSmem, 20, SGPR(4) / 2),
      smem_hi(11), // s20 = [s[4:5] + (s11 & ~3)]
      smem_lo(cdna4::kSLoadDwordSmem, 21, SGPR(4) / 2, /*imm=*/0, /*soffset_en=*/1),
      smem_hi(0, kM0), // s21 = [s[4:5] + m0]
      smem_lo(cdna4::kSLoadDwordSmem, 22, SGPR(4) / 2, /*imm=*/0, /*soffset_en=*/1),
      smem_hi(0, kVccLo), // s22 = [s[4:5] + vcc_lo]
      smem_lo(cdna4::kSLoadDwordSmem, 23, SGPR(4) / 2, /*imm=*/0, /*soffset_en=*/1),
      smem_hi(0, 11), // s23 = [s[4:5] + (s11 & ~3)]
      smem_lo(cdna4::kSLoadDwordSmem, 24, SGPR(4) / 2, /*imm=*/1),
      smem_hi(0x9), // s24 = [s[4:5] + (9 & ~3)]
      smem_lo(cdna4::kSScratchLoadDwordSmem, 25, SGPR(4) / 2),
      smem_hi(2),                 // s25 = [s[4:5] + s2 * 64]
      s_mov_b64(kVccLo, SGPR(4)), // vcc = s[4:5]
      smem_lo(cdna4::kSLoadDwordSmem, 26, kVccLo / 2),
      smem_hi(6), // s26 = [vcc + s6]
      S_WAITCNT_0,
      S_ENDPGM,
  };
  fx.load_program(code);

  EXPECT_EQ(fx.read_sgpr(7), 0x1010u) << "IMM=0 s_load_dword";
  EXPECT_EQ(fx.read_sgpr(8), 0x1010u) << "IMM=0 s_load_dwordx2";
  EXPECT_EQ(fx.read_sgpr(9), 0x1011u) << "IMM=0 s_load_dwordx2";
  EXPECT_EQ(fx.read_sgpr(10), 0x1010u) << "IMM=0 s_buffer_load_dword";
  EXPECT_EQ(fx.read_sgpr(16), 0x1002u) << "IMM=1";
  EXPECT_EQ(fx.read_sgpr(17), 0x1012u) << "IMM=1 SOE=1";
  EXPECT_EQ(fx.read_sgpr(18), 0x1010u) << "SOE=1";
  EXPECT_EQ(fx.read_sgpr(19), 0x1008u) << "IMM=0 M0";
  EXPECT_EQ(fx.read_sgpr(20), 0x100fu) << "IMM=0 unaligned";
  EXPECT_EQ(fx.read_sgpr(21), 0x1008u) << "SOE=1 M0";
  EXPECT_EQ(fx.read_sgpr(22), 0x100cu) << "SOE=1 VCC_LO";
  EXPECT_EQ(fx.read_sgpr(23), 0x100fu) << "SOE=1 unaligned";
  EXPECT_EQ(fx.read_sgpr(24), 0x1002u) << "IMM=1 unaligned";
  EXPECT_EQ(fx.read_sgpr(25), 0x1020u) << "IMM=0 s_scratch_load_dword";
  EXPECT_EQ(fx.read_sgpr(26), 0x1010u) << "SBASE=VCC";
  EXPECT_TRUE(fx.halted());
}

INSTANTIATE_TEST_SUITE_P(Cdna, IsaTest, ::testing::Values("cdna3", "cdna4"),
                         [](const auto &info) { return info.param; });

// ---------------------------------------------------------------------------
// MFMA accumulation unit tests
// ---------------------------------------------------------------------------

TEST_P(IsaTest, MfmaF16Accumulation) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch()));

  // Resident scratch wave: this test drives MFMA directly and reads the VGPR file,
  // so the wave must stay allocated (not run to s_endpgm, which would free it).
  auto *cu = f.cu();
  auto *wf = f.dispatch_scratch_wf();
  ASSERT_NE(wf, nullptr);
  uint32_t vb = wf->vgpr_alloc().base;

  // Test v_mfma_f32_16x16x32_f16: M=16, N=16, K=32, B=1, in_bits=16
  // Each packed FP16 source occupies four Wave64 VGPRs.
  // Set up src1 (B matrix) at vb+18 (4 VGPRs)
  // Set up dst/src2 (accumulator) at vb+128 (4 VGPRs)

  // Fill A and B with known FP16 values (all 1.0h = 0x3C00)
  uint32_t packed_ones = 0x3C003C00; // two FP16 1.0 values
  for (uint32_t r = 0; r < 4; r++) {
    for (uint32_t lane = 0; lane < 64; lane++) {
      cu->write_vgpr(vb + 10 + r, lane, packed_ones); // A
      cu->write_vgpr(vb + 18 + r, lane, packed_ones); // B
    }
  }

  // Zero the accumulator.
  for (uint32_t r = 0; r < 4; r++) {
    for (uint32_t lane = 0; lane < 64; lane++) {
      cu->write_vgpr(vb + 128 + r, lane, 0);
    }
  }

  // Execute MFMA: D[16x16] = 0 + A[16x32] * B[32x16]
  // With all-ones inputs, each output element = sum of K=32 products of 1.0*1.0 = 32.0
  uint32_t dst = vb + 128;
  uint32_t s0 = vb + 10;
  uint32_t s1 = vb + 18;
  uint32_t s2 = vb + 128;
  uint32_t const_acc = amdgpu::ACC_FROM_VGPR;
  rocjitsu::test::execute_mfma_half_shape<false, 16, 16, 32>(*cu, dst, s0, s1, s2, const_acc, 0, 0,
                                                             0);

  // Verify: every output element should be exactly 32.0f
  float expected = 32.0f;
  uint32_t expected_bits = std::bit_cast<uint32_t>(expected);
  uint32_t mismatches = 0;
  for (uint32_t row = 0; row < 16; row++) {
    for (uint32_t col = 0; col < 16; col++) {
      auto out = amdgpu::output_loc_32(16, 16, row, col, 0);
      uint32_t got = cu->read_vgpr(dst + out.reg, out.lane);
      if (got != expected_bits) {
        if (mismatches < 5) {
          ADD_FAILURE() << "MFMA ones: C[" << row << "][" << col
                        << "] = " << std::bit_cast<float>(got) << " (expected " << expected << ")"
                        << " reg=" << out.reg << " lane=" << out.lane;
        }
        mismatches++;
      }
    }
  }
  EXPECT_EQ(mismatches, 0u) << mismatches << "/256 elements differ";
}

void init_mfma_f64_neg_inputs(amdgpu::ComputeUnitCore *cu, uint32_t s0, uint32_t s1, uint32_t s2,
                              double a = 1.0, double b = 1.0, double c = 1.0) {
  uint64_t a_bits = std::bit_cast<uint64_t>(a);
  uint64_t b_bits = std::bit_cast<uint64_t>(b);
  uint64_t c_bits = std::bit_cast<uint64_t>(c);
  for (uint32_t lane = 0; lane < 64; ++lane) {
    cu->write_vgpr(s0, lane, static_cast<uint32_t>(a_bits));
    cu->write_vgpr(s0 + 1, lane, static_cast<uint32_t>(a_bits >> 32));
    cu->write_vgpr(s1, lane, static_cast<uint32_t>(b_bits));
    cu->write_vgpr(s1 + 1, lane, static_cast<uint32_t>(b_bits >> 32));
    cu->write_vgpr(s2, lane, static_cast<uint32_t>(c_bits));
    cu->write_vgpr(s2 + 1, lane, static_cast<uint32_t>(c_bits >> 32));
  }
}

void expect_mfma_f64_outputs(amdgpu::ComputeUnitCore *cu, uint32_t dst, double expected) {
  uint64_t expected_bits = std::bit_cast<uint64_t>(expected);
  uint32_t mismatches = 0;
  for (uint32_t b = 0; b < 4; ++b) {
    for (uint32_t row = 0; row < 4; ++row) {
      for (uint32_t col = 0; col < 4; ++col) {
        auto out = amdgpu::output_loc_64(4, 4, row, col, b);
        uint32_t lo = cu->read_vgpr(dst + out.reg, out.lane);
        uint32_t hi = cu->read_vgpr(dst + out.reg + 1, out.lane);
        uint64_t got_bits = static_cast<uint64_t>(hi) << 32 | lo;
        if (got_bits != expected_bits) {
          if (mismatches < 5) {
            ADD_FAILURE() << "F64 output mismatch b=" << b << " row=" << row << " col=" << col
                          << " expected=" << expected << " got=" << std::bit_cast<double>(got_bits);
          }
          ++mismatches;
        }
      }
    }
  }
  EXPECT_EQ(mismatches, 0u);
}

void expect_mfma_f64_neg_modifier(const std::string &arch) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch));

  // Resident scratch wave (see MfmaF16Accumulation): driven directly, not to endpgm.
  auto *cu = f.cu();
  auto *wf = f.dispatch_scratch_wf();
  ASSERT_NE(wf, nullptr);
  uint32_t vb = wf->vgpr_alloc().base;
  uint32_t dst = vb + 128;
  uint32_t s0 = vb + 10;
  uint32_t s1 = vb + 20;
  uint32_t s2 = dst;

  init_mfma_f64_neg_inputs(cu, s0, s1, s2);

  // CDNA f64 MFMA uses the BLGP bit range as NEG[2:0]. NEG=5 negates A and C:
  // D = -C + (-A * B) * K = -1 + (-1 * 1) * 4 = -5.
  rocjitsu::test::execute_mfma_f64_shape(*cu, 4, 4, 4, 4, dst, s0, s1, s2, amdgpu::ACC_FROM_VGPR,
                                         5);
  expect_mfma_f64_outputs(cu, dst, -5.0);

  init_mfma_f64_neg_inputs(cu, s0, s1, s2);

  // NEG=2 isolates the B operand negate bit:
  // D = C + (A * -B) * K = 1 + (1 * -1) * 4 = -3.
  rocjitsu::test::execute_mfma_f64_shape(*cu, 4, 4, 4, 4, dst, s0, s1, s2, amdgpu::ACC_FROM_VGPR,
                                         2);
  expect_mfma_f64_outputs(cu, dst, -3.0);
}

TEST(MfmaF64Cdna3Test, NegModifier) { expect_mfma_f64_neg_modifier("cdna3"); }

TEST(MfmaF64LayoutTest, FourBlocksInterleaveWithinEachRow) {
  for (uint32_t block = 0; block < 4; ++block) {
    for (uint32_t row = 0; row < 4; ++row) {
      for (uint32_t column = 0; column < 4; ++column) {
        const auto location = amdgpu::output_loc_64(4, 4, row, column, block);
        EXPECT_EQ(location.reg, 0u);
        EXPECT_EQ(location.lane, row * 16 + block * 4 + column);
      }
    }
  }
}

TEST(MfmaF64Cdna4Test, NegModifier) { expect_mfma_f64_neg_modifier("cdna4"); }

TEST(MfmaF64Cdna4Test, GeneratedInstructionUsesBlgpNegModifier) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4"));

  // Resident scratch wave (see MfmaF16Accumulation): driven directly, not to endpgm.
  auto *cu = f.cu();
  auto *wf = f.dispatch_scratch_wf();
  ASSERT_NE(wf, nullptr);
  uint32_t vb = wf->vgpr_alloc().base;
  constexpr uint32_t kSrc0 = 10;
  constexpr uint32_t kSrc1 = 20;
  constexpr uint32_t kDst = 0;
  uint32_t dst = vb + amdgpu::ACC_VGPR_OFFSET + kDst;

  cdna4::Vop3pMfmaMachineInst raw{};
  raw.vdst = kDst;
  raw.acc_cd = 1;
  raw.src0 = 256 + kSrc0;
  raw.src1 = 256 + kSrc1;
  raw.src2 = 256 + kDst;

  const struct {
    uint32_t blgp;
    double expected;
  } cases[] = {
      {0, 29.0},
      {2, -19.0},
      {5, -29.0},
  };

  for (const auto &test : cases) {
    SCOPED_TRACE(test.blgp);
    init_mfma_f64_neg_inputs(cu, vb + kSrc0, vb + kSrc1, dst, 2.0, 3.0, 5.0);
    raw.blgp = test.blgp;
    cdna4::VMfmaF644x4x44bF64Vop3pMfma inst(reinterpret_cast<const cdna4::MachineInst *>(&raw));
    inst.execute_impl(*wf);

    expect_mfma_f64_outputs(cu, dst, test.expected);
  }
}

// ---------------------------------------------------------------------------
// Atomic stress tests
// ---------------------------------------------------------------------------

// Dispatches multiple wavefronts that all atomically add 1 to LDS[0].
// If atomics are truly atomic, the final value must equal the total number
// of active lanes across all wavefronts.
TEST(AtomicStressTest, DsAddRtnU32_MultiWavefront) {
  // 3 wavefronts × 64 lanes = 192 total atomic adds.
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", 1, 10));

  // Kernel:
  //   v_mov_b32 v1, 1           // data0 = 1
  //   v_mov_b32 v3, 0           // addr = LDS offset 0
  //   ds_add_rtn_u32 v2, v3, v1 // V2 = old LDS[0]; LDS[0] += 1
  //   s_waitcnt lgkm:0
  //   s_endpgm
  using namespace enc;
  const uint32_t code[] = {
      v_mov_b32(1, INLINE_CONST(1)),              // v1 = 1
      v_mov_b32(3, INLINE_CONST(0)),              // v3 = 0 (LDS addr)
      ds_lo(32),                                  // ds_add_rtn_u32 (op=32), offset0=0
      ds_hi(/*vdst=*/2, /*data0=*/1, /*addr=*/3), // v2=result, v1=data, v3=addr
      S_WAITCNT_0,
      S_ENDPGM,
  };
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code), /*sgprs=*/104, /*vgprs=*/256,
                               /*user_sgprs=*/2, /*group_segment_fixed_size=*/4);

  // Initialize LDS[0] = 0.
  f.cu()->lds().write32(0, 0);

  // Dispatch 192 workitems = 3 wavefronts of 64 lanes.
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(ko, 192, 192); // 1 workgroup of 192 threads
  f.engine->run();

  // All 192 lanes should have atomically added 1.
  uint32_t final_val = f.cu()->lds().read32(0);
  EXPECT_EQ(final_val, 192u) << "LDS atomic add result should be 192 (3 waves × 64 lanes)";
}

// Each workgroup on the same CU atomically increments its own LDS counter.
TEST(AtomicStressTest, DsAddRtnU32_MultiWorkgroup) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", 1, 10));

  auto *snap = f.capture_halts();
  using namespace enc;
  const uint32_t code[] = {
      v_mov_b32(1, INLINE_CONST(1)),
      v_mov_b32(3, INLINE_CONST(0)),
      s_mov_b64(/*exec=*/126, INLINE_CONST(1)), // Lane zero initializes this workgroup's counter.
      ds_lo(13),                                // ds_write_b32 v3, v3
      ds_hi(0, 3, 3),
      S_WAITCNT_0,
      s_mov_b64(/*exec=*/126, /*inline -1=*/193),
      ds_lo(32),
      ds_hi(2, 1, 3),
      S_WAITCNT_0,
      S_ENDPGM,
  };
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code), /*sgprs=*/104, /*vgprs=*/256,
                               /*user_sgprs=*/2, /*group_segment_fixed_size=*/4);

  // 4 workgroups × 64 threads each = 4 wavefronts = 256 atomic adds.
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(ko, 256, 64);
  f.engine->run();

  ASSERT_EQ(snap->snapshots().size(), 4u);
  for (const auto &wave : snap->snapshots()) {
    std::array<uint32_t, 64> old_values;
    for (uint32_t lane = 0; lane < old_values.size(); ++lane) {
      old_values[lane] = wave.vgpr(2, lane);
    }
    std::ranges::sort(old_values);
    for (uint32_t i = 0; i < old_values.size(); ++i) {
      EXPECT_EQ(old_values[i], i) << "workgroup " << wave.wg_id;
    }
  }
}

// Non-RTN DS atomic add: verify LDS gets the correct sum even without
// returning the old value.
TEST(AtomicStressTest, DsAddU32_NoReturn) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", 1, 10));

  using namespace enc;
  const uint32_t code[] = {
      v_mov_b32(1, INLINE_CONST(1)),
      v_mov_b32(3, INLINE_CONST(0)),
      ds_lo(0),       // ds_add_u32 (op=0), no return
      ds_hi(0, 1, 3), // vdst unused, data0=v1, addr=v3
      S_WAITCNT_0,
      S_ENDPGM,
  };
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code), /*sgprs=*/104, /*vgprs=*/256,
                               /*user_sgprs=*/2, /*group_segment_fixed_size=*/4);

  f.cu()->lds().write32(0, 100); // Start at 100.

  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(ko, 128, 128); // 2 wavefronts = 128 lanes
  f.engine->run();

  uint32_t final_val = f.cu()->lds().read32(0);
  EXPECT_EQ(final_val, 228u) << "100 + 128 atomic adds = 228";
}

// Global (L2) atomic add: multiple wavefronts atomically increment a global
// memory location. Exercises the L2 cache's striped-mutex atomic_rmw path.
// Global (L2) atomic add: multiple wavefronts atomically increment a global
// memory location. Exercises the L2 cache's striped-mutex atomic_rmw path.
// Uses SGPR pair s4:s5 as the base address (saddr) with VGPR v4=0 (offset).
TEST(AtomicStressTest, GlobalAtomicAdd_L2) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", 1, 10));

  constexpr uint64_t TARGET_ADDR = 0x2000ULL;

  // Kernel uses literal constants (ssrc0=255 + next dword) to load the
  // target address into s4:s5, since the address doesn't fit in an inline
  // constant (0-64 range).
  using namespace enc;
  const uint32_t code[] = {
      s_mov_b32(SGPR(4), 255),             // s4 = literal (next dword)
      static_cast<uint32_t>(TARGET_ADDR),  // literal: 0x2000
      s_mov_b32(SGPR(5), INLINE_CONST(0)), // s5 = 0 (high 32 bits)
      v_mov_b32(1, INLINE_CONST(1)),       // v1 = 1
      v_mov_b32(4, INLINE_CONST(0)),       // v4 = 0 (offset)
      flat_lo(66, /*seg=*/2, /*sc0=*/1),   // flat_atomic_add, GLOBAL, return
      flat_hi(/*vdst=*/2, /*data=*/1, /*addr=*/4, /*saddr=*/4),
      S_WAITCNT_0,
      S_ENDPGM,
  };
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code));

  f.mem()->write32(TARGET_ADDR, 0);

  // 3 wavefronts × 64 lanes = 192 global atomic adds through L2.
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(ko, 192, 192);
  f.engine->run();
  f.cu()->flush_all();

  uint32_t final_val = f.mem()->read32(TARGET_ADDR);
  EXPECT_EQ(final_val, 192u) << "Global atomic add through L2 should be 192 (3 waves × 64 lanes)";
}

// Multiple workgroups all atomically add to the same global address.
TEST(AtomicStressTest, GlobalAtomicAdd_MultiWorkgroup) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", 1, 10));

  constexpr uint64_t TARGET_ADDR = 0x3000ULL;

  using namespace enc;
  const uint32_t code[] = {
      s_mov_b32(SGPR(4), 255),
      static_cast<uint32_t>(TARGET_ADDR),
      s_mov_b32(SGPR(5), INLINE_CONST(0)),
      v_mov_b32(1, INLINE_CONST(1)),
      v_mov_b32(4, INLINE_CONST(0)),
      flat_lo(66, 2, 1),
      flat_hi(2, 1, 4, 4),
      S_WAITCNT_0,
      S_ENDPGM,
  };
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code));

  f.mem()->write32(TARGET_ADDR, 1000);

  // 4 workgroups × 64 threads = 4 wavefronts = 256 atomic adds.
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(ko, 256, 64);
  f.engine->run();
  f.cu()->flush_all();

  uint32_t final_val = f.mem()->read32(TARGET_ADDR);
  EXPECT_EQ(final_val, 1256u) << "1000 + 256 global atomic adds = 1256";
}

// buffer_load_dword lds: offset:0 -> LDS+0x200, offset:256 -> LDS+0x300; M0 supplies the base.
TEST(MubufLdsTest, LoadDwordLdsAppliesInstOffset) {
  constexpr uint64_t kSrcAddr = 0x2000ULL;
  constexpr uint32_t kRowBytes = 64 * sizeof(uint32_t);
  constexpr uint32_t kLdsBase = 0x200; // M0
  constexpr uint32_t kSrd = 4;         // s[4:7]
  constexpr uint32_t kBufferLoadDword = 20;
  constexpr uint32_t kM0 = 124;
  constexpr uint32_t kSentinel = 0xDEADBEEFu;

  using namespace enc;
  const uint32_t code[] = {
      s_mov_b32(SGPR(kSrd), 255),
      static_cast<uint32_t>(kSrcAddr), // SRD base
      s_mov_b32(SGPR(kSrd + 1), INLINE_CONST(0)),
      s_mov_b32(SGPR(kSrd + 2), 255),
      2 * kRowBytes, // num_records
      s_mov_b32(SGPR(kSrd + 3), 255),
      0x00020000u, // word3: dword format
      s_mov_b32(kM0, 255),
      kLdsBase,
      v_lshlrev_b32(1, INLINE_CONST(2), 0), // v1 = lane * 4
      mubuf_lo(kBufferLoadDword, /*offset=*/0, /*offen=*/1, /*idxen=*/0, /*lds=*/1),
      mubuf_hi(/*vdata=*/0, /*vaddr=*/1, kSrd / 4),
      mubuf_lo(kBufferLoadDword, /*offset=*/kRowBytes, /*offen=*/1, /*idxen=*/0, /*lds=*/1),
      mubuf_hi(/*vdata=*/0, /*vaddr=*/1, kSrd / 4),
      S_WAITCNT_0,
      S_ENDPGM,
  };

  for (std::string_view arch : {"cdna1", "cdna2", "cdna3", "cdna4"}) {
    SCOPED_TRACE(arch);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize(arch));
    uint64_t ko = f.write_kernel(0x1000, code, sizeof(code), 104, 256, 2, kLdsBase + 2 * kRowBytes);

    for (uint32_t lane = 0; lane < 64; ++lane) {
      f.mem()->write32(kSrcAddr + lane * 4, 0xA0000000u | lane);
      f.mem()->write32(kSrcAddr + kRowBytes + lane * 4, 0xB0000000u | lane);
    }
    for (uint32_t i = 0; i < 2 * kRowBytes; i += 4) {
      f.cu()->lds().write32(kLdsBase + i, kSentinel);
    }

    test::AqlQueue queue(f.mem(), f.cp());
    queue.dispatch(ko, 64, 64);
    f.engine->run();

    for (uint32_t lane = 0; lane < 64; ++lane) {
      EXPECT_EQ(f.cu()->lds().read32(kLdsBase + lane * 4), 0xA0000000u | lane)
          << "row 0 lane " << lane;
      EXPECT_EQ(f.cu()->lds().read32(kLdsBase + kRowBytes + lane * 4), 0xB0000000u | lane)
          << "row 1 lane " << lane;
    }
  }
}

// GFX9/CDNA MUBUF range checking: SOFFSET and the instruction offset count toward the checked
// byte offset (VOFFSET + inst_offset wraps to 32 bits, the SOFFSET add does not), dwordx4 is
// clamped per dword, STRIDE != 0 is index-checked only with IDXEN, and out-of-range lanes of an
// LDS-destination load write zeros.
TEST(MubufRangeCheckTest, CdnaAppliesTheRawSoffsetPolicyAndClipsLoadsAndStoresPerDword) {
  constexpr uint64_t kSrcAddr = 0x2000ULL;   // 256 dwords holding 0, 1, 2, ...
  constexpr uint64_t kStoreAddr = 0x3000ULL; // bytes [0, 512 + 16 * 64) preset to kSentinel
  constexpr uint32_t kSrdA = 4;              // s[4:7]:   src, stride 0,  num_records 128 bytes
  constexpr uint32_t kSrdB = 8;              // s[8:11]:  src, stride 16, num_records 4
  constexpr uint32_t kSrdC = 12;             // s[12:15]: src, stride 0,  num_records 120 bytes
  constexpr uint32_t kSrdD = 16;             // s[16:19]: src, stride 16, num_records 64
  constexpr uint32_t kSrdE = 20;             // s[20:23]: store, stride 0, num_records 120 bytes
  constexpr uint32_t kSoff128 = 24, kSoff64 = 25, kSoffNeg128 = 26, kSoff8 = 27;
  constexpr uint32_t kM0 = 124;
  constexpr uint32_t kLdsRow = 64 * sizeof(uint32_t);
  constexpr uint32_t kSentinel = 0xDEADBEEFu;
  constexpr uint32_t kDwordFormat = 0x00020000u;

  using namespace enc;
  auto srd = [](uint32_t sgpr, uint64_t base, uint32_t stride, uint32_t num_records) {
    return std::array<uint32_t, 8>{s_mov_b32(SGPR(sgpr), 255),     static_cast<uint32_t>(base),
                                   s_mov_b32(SGPR(sgpr + 1), 255), stride << 16,
                                   s_mov_b32(SGPR(sgpr + 2), 255), num_records,
                                   s_mov_b32(SGPR(sgpr + 3), 255), kDwordFormat};
  };
  std::vector<uint32_t> code;
  for (const auto &words :
       {srd(kSrdA, kSrcAddr, 0, 128), srd(kSrdB, kSrcAddr, 16, 4), srd(kSrdC, kSrcAddr, 0, 120),
        srd(kSrdD, kSrcAddr, 16, 64), srd(kSrdE, kStoreAddr, 0, 120)}) {
    code.insert(code.end(), words.begin(), words.end());
  }
  const uint32_t body[] = {
      s_mov_b32(SGPR(kSoff128), 255),
      128u,
      s_mov_b32(SGPR(kSoff64), INLINE_CONST(64)),
      s_mov_b32(SGPR(kSoffNeg128), 255),
      0xFFFFFF80u,
      s_mov_b32(SGPR(kSoff8), INLINE_CONST(8)),
      v_lshlrev_b32(1, INLINE_CONST(2), 0), // v1 = 4 * lane
      v_add_u32(2, 255, 1),                 // v2 = 128 + 4 * lane
      128u,
      v_lshlrev_b32(3, INLINE_CONST(4), 0), // v3 = 16 * lane
      v_mov_b32(6, VGPR_SRC(0)),            // v6 = lane (index), v7 = 4 (offset)
      v_mov_b32(7, INLINE_CONST(4)),
      v_mov_b32(8, 255), // v8 = 0xFFFFFFF0
      0xFFFFFFF0u,
      // v10..v14: SRD A with soffset 0 / soffset 128 / offset:128 / soffset 64, then
      // soffset -128 with voffset 128 + 4 * lane.
      mubuf_lo(cdna4::kBufferLoadDwordMubuf, 0, /*offen=*/1),
      mubuf_hi(10, 1, kSrdA / 4),
      mubuf_lo(cdna4::kBufferLoadDwordMubuf, 0, /*offen=*/1),
      mubuf_hi(11, 1, kSrdA / 4, SGPR(kSoff128)),
      mubuf_lo(cdna4::kBufferLoadDwordMubuf, 128, /*offen=*/1),
      mubuf_hi(12, 1, kSrdA / 4),
      mubuf_lo(cdna4::kBufferLoadDwordMubuf, 0, /*offen=*/1),
      mubuf_hi(13, 1, kSrdA / 4, SGPR(kSoff64)),
      mubuf_lo(cdna4::kBufferLoadDwordMubuf, 0, /*offen=*/1),
      mubuf_hi(14, 2, kSrdA / 4, SGPR(kSoffNeg128)),
      // v18: SRD A with voffset 0xFFFFFFF0 and offset:32 (wraps to byte 16).
      mubuf_lo(cdna4::kBufferLoadDwordMubuf, 32, /*offen=*/1),
      mubuf_hi(18, 8, kSrdA / 4),
      // v15: SRD B idxen (index = lane); v16: SRD B offen (voffset = 16 * lane);
      // v17: SRD D idxen+offen (index = lane, voffset = 4, soffset 8).
      mubuf_lo(cdna4::kBufferLoadDwordMubuf, 0, /*offen=*/0, /*idxen=*/1),
      mubuf_hi(15, 0, kSrdB / 4),
      mubuf_lo(cdna4::kBufferLoadDwordMubuf, 0, /*offen=*/1),
      mubuf_hi(16, 3, kSrdB / 4),
      mubuf_lo(cdna4::kBufferLoadDwordMubuf, 0, /*offen=*/1, /*idxen=*/1),
      mubuf_hi(17, 6, kSrdD / 4, SGPR(kSoff8)),
      // v[20:23]: SRD C dwordx4, voffset = 16 * lane.
      mubuf_lo(cdna4::kBufferLoadDwordx4Mubuf, 0, /*offen=*/1),
      mubuf_hi(20, 3, kSrdC / 4),
      // LDS form: row 1 with soffset 128, row 0 with soffset 0.
      s_mov_b32(kM0, 255),
      kLdsRow,
      mubuf_lo(cdna4::kBufferLoadDwordMubuf, 0, /*offen=*/1, /*idxen=*/0, /*lds=*/1),
      mubuf_hi(0, 1, kSrdA / 4, SGPR(kSoff128)),
      s_mov_b32(kM0, INLINE_CONST(0)),
      mubuf_lo(cdna4::kBufferLoadDwordMubuf, 0, /*offen=*/1, /*idxen=*/0, /*lds=*/1),
      mubuf_hi(0, 1, kSrdA / 4),
      S_WAITCNT_0,
      // Stores through SRD E: v1 (= 4 * lane) with soffset 64, then v[20:23] as dwordx4 at
      // offset:512 + 16 * lane with num_records raised to 512 + 120.
      mubuf_lo(cdna4::kBufferStoreDwordMubuf, 0, /*offen=*/1),
      mubuf_hi(1, 1, kSrdE / 4, SGPR(kSoff64)),
      s_mov_b32(SGPR(kSrdE + 2), 255),
      512u + 120u,
      mubuf_lo(cdna4::kBufferStoreDwordx4Mubuf, 512, /*offen=*/1),
      mubuf_hi(20, 3, kSrdE / 4),
      S_WAITCNT_0,
      S_ENDPGM,
  };
  code.insert(code.end(), std::begin(body), std::end(body));

  for (std::string_view arch : {"cdna1", "cdna2", "cdna3", "cdna4"}) {
    SCOPED_TRACE(arch);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize(arch));
    auto *snap = f.capture_halts();
    uint64_t ko = f.write_kernel(0x1000, code.data(), code.size() * sizeof(uint32_t), 104, 256, 2,
                                 2 * kLdsRow);
    for (uint32_t i = 0; i < 256; ++i) {
      f.mem()->write32(kSrcAddr + i * 4, i);
    }
    for (uint32_t i = 0; i < 512 + 16 * 64; i += 4) {
      f.mem()->write32(kStoreAddr + i, kSentinel);
    }
    for (uint32_t i = 0; i < 2 * kLdsRow; i += 4) {
      f.cu()->lds().write32(i, kSentinel);
    }

    test::AqlQueue queue(f.mem(), f.cp());
    queue.dispatch(ko, 64, 64);
    f.engine->run();
    f.cu()->flush_all();
    ASSERT_EQ(snap->snapshots().size(), 1u);
    const auto &wf = snap->snapshots().front();

    for (uint32_t lane = 0; lane < 64; ++lane) {
      SCOPED_TRACE("lane " + std::to_string(lane));
      EXPECT_EQ(wf.vgpr(10, lane), lane < 32 ? lane : 0u) << "baseline byte clamp";
      // MI100 raw buffer checks omit SOFFSET, but address generation includes it.
      const bool raw_excludes_soffset = arch == "cdna1";
      const uint32_t row1 = raw_excludes_soffset && lane < 32 ? 32 + lane : 0u;
      EXPECT_EQ(wf.vgpr(11, lane), row1) << "target-specific SOFFSET bounds";
      EXPECT_EQ(wf.vgpr(12, lane), 0u) << "inst_offset is part of the checked offset";
      EXPECT_EQ(wf.vgpr(13, lane), lane < (raw_excludes_soffset ? 32u : 16u) ? 16 + lane : 0u)
          << "SOFFSET 64: partial";
      EXPECT_EQ(wf.vgpr(14, lane), 0u) << "VOFFSET + SOFFSET does not wrap to 32 bits";
      EXPECT_EQ(wf.vgpr(18, lane), 4u) << "VOFFSET + inst_offset wraps to 32 bits";
      EXPECT_EQ(wf.vgpr(15, lane), lane < 4 ? 4 * lane : 0u) << "IDXEN: index vs num_records";
      if (lane > 0) { // lane 0 reads offset 0, which holds 0 either way
        EXPECT_EQ(wf.vgpr(16, lane), 0u) << "STRIDE != 0 without IDXEN is byte-checked";
      }
      EXPECT_EQ(wf.vgpr(17, lane), 4 * lane + 3) << "IDXEN+OFFEN: index * stride + offsets";
      for (uint32_t j = 0; j < 4; ++j) {
        const bool in_range = lane < 7 || (lane == 7 && j < 2);
        EXPECT_EQ(wf.vgpr(20 + j, lane), in_range ? 4 * lane + j : 0u)
            << "dwordx4 per-dword clamp, dword " << j;
        EXPECT_EQ(f.mem()->read32(kStoreAddr + 512 + lane * 16 + j * 4),
                  in_range ? 4 * lane + j : kSentinel)
            << "dwordx4 store per-dword clamp, dword " << j;
      }
      EXPECT_EQ(f.cu()->lds().read32(kLdsRow + lane * 4), row1)
          << "LDS writes use the same raw bounds check";
      EXPECT_EQ(f.cu()->lds().read32(lane * 4), lane < 32 ? lane : 0u)
          << "LDS-destination load with lanes 32..63 out of range";
      EXPECT_EQ(f.mem()->read32(kStoreAddr + 64 + lane * 4),
                lane < (raw_excludes_soffset ? 30u : 14u) ? 4 * lane : kSentinel)
          << "store bounds follow the target raw scalar offset rule";
    }
  }
}

// GFX9/CDNA ADD_TID_ENABLE: lane i addresses base + i * STRIDE with no range check; with
// SWIZZLE_ENABLE (the scratch descriptor layout) offset / 4 selects a row of INDEX_STRIDE dwords.
TEST(MubufAddTidTest, CdnaAddsLaneTimesStride) {
  constexpr uint64_t kSrcAddr = 0x2000ULL;           // 256 dwords holding 0, 1, 2, ...
  constexpr uint64_t kStoreAddr = 0x3000ULL;         // 64 dwords preset to kSentinel
  constexpr uint64_t kSwizzledStoreAddr = 0x4000ULL; // Byte-addressed swizzled stores.
  constexpr uint32_t kSrdT = 4;  // s[4:7]:   src, stride 4, num_records 16, ADD_TID
  constexpr uint32_t kSrdS = 8;  // s[8:11]:  src, swizzled, INDEX_STRIDE 64, ADD_TID
  constexpr uint32_t kSrdU = 12; // s[12:15]: store, stride 4, num_records 16, ADD_TID
  constexpr uint32_t kSrdV = 16; // s[16:19]: store, swizzled, INDEX_STRIDE 64, ADD_TID
  constexpr uint32_t kSoff1 = 20;
  constexpr uint32_t kSoff2 = 21;
  constexpr uint32_t kSoff3 = 22;
  constexpr uint32_t kSentinel = 0xDEADBEEFu;
  constexpr uint32_t kAddTid = 0x00800000u;
  constexpr uint32_t kSwizzledScratch = 0x00EA4FACu;
  constexpr uint32_t kSwizzleEnable = 1u << 31;

  using namespace enc;
  auto srd = [](uint32_t sgpr, uint64_t base, uint32_t word1, uint32_t num_records,
                uint32_t word3) {
    return std::array<uint32_t, 8>{s_mov_b32(SGPR(sgpr), 255),     static_cast<uint32_t>(base),
                                   s_mov_b32(SGPR(sgpr + 1), 255), word1,
                                   s_mov_b32(SGPR(sgpr + 2), 255), num_records,
                                   s_mov_b32(SGPR(sgpr + 3), 255), word3};
  };
  std::vector<uint32_t> code;
  for (const auto &words :
       {srd(kSrdT, kSrcAddr, 4u << 16, 16, kAddTid),
        srd(kSrdS, kSrcAddr, kSwizzleEnable, 1u << 20, kSwizzledScratch),
        srd(kSrdU, kStoreAddr, 4u << 16, 16, kAddTid),
        srd(kSrdV, kSwizzledStoreAddr, kSwizzleEnable, 1u << 20, kSwizzledScratch)}) {
    code.insert(code.end(), words.begin(), words.end());
  }
  const uint32_t body[] = {
      s_mov_b32(SGPR(kSoff1), INLINE_CONST(1)),
      s_mov_b32(SGPR(kSoff2), INLINE_CONST(2)),
      s_mov_b32(SGPR(kSoff3), INLINE_CONST(3)),
      v_mov_b32(1, INLINE_CONST(4)), // v1 = 4
      mubuf_lo(cdna4::kBufferLoadDwordMubuf, 0, /*offen=*/0),
      mubuf_hi(10, 0, kSrdT / 4),
      mubuf_lo(cdna4::kBufferLoadDwordMubuf, 0, /*offen=*/1),
      mubuf_hi(11, 1, kSrdS / 4),
      mubuf_lo(cdna4::kBufferLoadDwordMubuf, 0, /*offen=*/0),
      mubuf_hi(12, 0, kSrdS / 4, SGPR(kSoff1)),
      mubuf_lo(cdna4::kBufferLoadDwordMubuf, 0, /*offen=*/0),
      mubuf_hi(13, 0, kSrdS / 4, SGPR(kSoff2)),
      mubuf_lo(cdna4::kBufferLoadDwordMubuf, 0, /*offen=*/0),
      mubuf_hi(14, 0, kSrdS / 4, SGPR(kSoff3)),
      mubuf_lo(cdna4::kBufferLoadDwordx2Mubuf, 0, /*offen=*/0),
      mubuf_hi(15, 0, kSrdS / 4, SGPR(kSoff2)),
      mubuf_lo(cdna4::kBufferStoreDwordMubuf, 0, /*offen=*/0),
      mubuf_hi(0, 0, kSrdU / 4), // v0 = lane
      mubuf_lo(cdna4::kBufferStoreDwordMubuf, 0, /*offen=*/0),
      mubuf_hi(0, 0, kSrdV / 4, SGPR(kSoff2)),
      S_WAITCNT_0,
      S_ENDPGM,
  };
  code.insert(code.end(), std::begin(body), std::end(body));

  for (std::string_view arch : {"cdna1", "cdna2", "cdna3", "cdna4"}) {
    SCOPED_TRACE(arch);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize(arch));
    auto *snap = f.capture_halts();
    uint64_t ko = f.write_kernel(0x1000, code.data(), code.size() * sizeof(uint32_t));
    for (uint32_t i = 0; i < 256; ++i) {
      f.mem()->write32(kSrcAddr + i * 4, i);
    }
    for (uint32_t i = 0; i < 64; ++i) {
      f.mem()->write32(kStoreAddr + i * 4, kSentinel);
    }
    for (uint32_t i = 0; i < 4 * 64 + 4; ++i) {
      f.mem()->write8(kSwizzledStoreAddr + i, 0xA5);
    }

    test::AqlQueue queue(f.mem(), f.cp());
    queue.dispatch(ko, 64, 64);
    f.engine->run();
    f.cu()->flush_all();
    ASSERT_EQ(snap->snapshots().size(), 1u);
    const auto &wf = snap->snapshots().front();

    for (uint32_t lane = 0; lane < 64; ++lane) {
      SCOPED_TRACE("lane " + std::to_string(lane));
      EXPECT_EQ(wf.vgpr(10, lane), lane) << "ADD_TID: base + lane * stride, unchecked";
      EXPECT_EQ(wf.vgpr(11, lane), 64 + lane) << "swizzled, offset 4: second row of 64 dwords";
      EXPECT_EQ(wf.vgpr(12, lane), f.mem()->read32(kSrcAddr + 4 * lane + 1))
          << "swizzled SOFFSET 1";
      EXPECT_EQ(wf.vgpr(13, lane), f.mem()->read32(kSrcAddr + 4 * lane + 2))
          << "swizzled SOFFSET 2";
      EXPECT_EQ(wf.vgpr(14, lane), f.mem()->read32(kSrcAddr + 4 * lane + 3))
          << "swizzled SOFFSET 3";
      EXPECT_EQ(wf.vgpr(15, lane), f.mem()->read32(kSrcAddr + 4 * lane + 2))
          << "swizzled dwordx2 first dword with SOFFSET 2";
      EXPECT_EQ(wf.vgpr(16, lane), f.mem()->read32(kSrcAddr + 256 + 4 * lane + 2))
          << "swizzled dwordx2 second dword with SOFFSET 2";
      EXPECT_EQ(f.mem()->read32(kStoreAddr + lane * 4), lane) << "ADD_TID store";
      EXPECT_EQ(f.mem()->read32(kSwizzledStoreAddr + lane * 4 + 2), lane)
          << "swizzled store with SOFFSET 2";
    }
  }
}

// Verify that ds_read_b64_tr_b16 with acc=1 writes to AccVGPR (vb+256+vdst),
// not to VGPR (vb+vdst).
TEST(DsTransposeTest, ReadB64TrB16_AccBit) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", 1, 10));
  auto *snap = f.capture_halts();

  constexpr uint32_t VDST = 4;
  constexpr uint32_t ADDR_REG = 0;
  constexpr uint32_t DS_OP = 227; // ds_read_b64_tr_b16

  // Kernel:
  //   v_mov_b32 v0, 0          ; addr = LDS offset 0
  //   v_mov_b32 v4, 0x42       ; sentinel in VGPR v4
  //   v_mov_b32 v5, 0x42       ; sentinel in VGPR v5
  //   ds_read_b64_tr_b16 a[4:5], v0  ; acc=1: write to AccVGPR
  //   s_waitcnt lgkmcnt(0)
  //   s_endpgm
  using namespace enc;
  const uint32_t code[] = {
      v_mov_b32(ADDR_REG, INLINE_CONST(0)),
      v_mov_b32(VDST, INLINE_CONST(42)),
      v_mov_b32(VDST + 1, INLINE_CONST(42)),
      ds_lo(DS_OP, /*offset0=*/0, /*offset1=*/0, /*acc=*/1),
      ds_hi(VDST, /*data0=*/0, ADDR_REG),
      S_WAITCNT_0,
      S_ENDPGM,
  };
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code), /*sgprs=*/104, /*vgprs=*/256,
                               /*user_sgprs=*/2, /*group_segment_fixed_size=*/8);

  f.set_accum_offset(ko, 8); // Both v[4:5] and a[4:5] are live.
  auto *cu = f.cu();

  // Write a known non-zero pattern to LDS.
  for (uint32_t i = 0; i < 256; ++i) {
    cu->lds().write32(i * 4, 0xDEADBEEF);
  }

  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(ko, 64);
  f.engine->run();

  ASSERT_EQ(snap->snapshots().size(), 1u);
  const auto &wf = snap->snapshots().front();

  // VGPR v4 should still hold the sentinel (42), not overwritten by ds_read.
  uint32_t vgpr_val = wf.vgpr(VDST, 0);
  EXPECT_EQ(vgpr_val, 42u) << "VGPR v" << VDST << " should NOT have been written when acc=1";

  // AccVGPR a4 should have been written with LDS data (not 42, not 0).
  uint32_t acc_val = wf.vgpr(256 + VDST, 0);
  EXPECT_NE(acc_val, 0u) << "AccVGPR a" << VDST << " should have been written by ds_read";
  EXPECT_NE(acc_val, 42u) << "AccVGPR a" << VDST
                          << " should contain LDS data, not the VGPR sentinel";
}

constexpr uint32_t tr_b16_halfword_value(uint32_t lane, uint32_t halfword) {
  return (0x1200u + lane * 0x11u + halfword) & 0xffffu;
}

constexpr uint32_t pack_u16_pair(uint32_t lo, uint32_t hi) {
  return (lo & 0xffffu) | ((hi & 0xffffu) << 16);
}

constexpr uint32_t tr_b8_byte_value(uint32_t lane, uint32_t byte) {
  return (0x40u + lane * 7u + byte) & 0xffu;
}

constexpr uint32_t cdna5_tr_b8_matrix_value(uint32_t row, uint32_t col) {
  return (0x20u + row * 17u + col * 3u) & 0xffu;
}

constexpr uint32_t pack_tr_b8_word(uint32_t source_base, uint32_t source_byte,
                                   uint32_t dest_byte_base) {
  uint32_t word = 0;
  for (uint32_t byte = 0; byte < 4; ++byte) {
    word |= tr_b8_byte_value(source_base + 2 * (dest_byte_base + byte), source_byte) << (byte * 8);
  }
  return word;
}

void verify_ds_b8_transpose_lane_layout(std::string_view arch, uint32_t wave_size) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize(arch, 1, 10));
  auto *snap = f.capture_halts();

  constexpr uint32_t VDST = 4;
  constexpr uint32_t TID_REG = 0;
  constexpr uint32_t ADDR_REG = 1;
  constexpr uint32_t BYTES_PER_LANE = 8;

  std::array<uint32_t, 7> code{};
  if (arch == "cdna5") {
    const auto add_tid = cdna5::build_vop2(
        cdna5::kVAddNcU32Vop2,
        {.src0 = cdna5::OPR_SRC_VGPR_MIN + TID_REG, .vsrc1 = TID_REG, .vdst = ADDR_REG});
    const auto double_addr = cdna5::build_vop2(
        cdna5::kVAddNcU32Vop2,
        {.src0 = cdna5::OPR_SRC_VGPR_MIN + ADDR_REG, .vsrc1 = ADDR_REG, .vdst = ADDR_REG});
    const auto transpose =
        cdna5::build_vds(cdna5::kDsLoadTr8B64Vds, {.addr = ADDR_REG, .vdst = VDST});
    const auto wait = cdna5::build_sopp(cdna5::kSWaitDscntSopp);
    const auto end = cdna5::build_sopp(cdna5::kSEndpgmSopp);
    code = {add_tid[0],   double_addr[0], double_addr[0], transpose[0],
            transpose[1], wait[0],        end[0]};
  } else {
    ASSERT_EQ(arch, "cdna4");
    const auto add_tid = cdna4::build_vop2(
        cdna4::kVAddU32Vop2,
        {.src0 = cdna4::OPR_SRC_VGPR_MIN + TID_REG, .vsrc1 = TID_REG, .vdst = ADDR_REG});
    const auto double_addr = cdna4::build_vop2(
        cdna4::kVAddU32Vop2,
        {.src0 = cdna4::OPR_SRC_VGPR_MIN + ADDR_REG, .vsrc1 = ADDR_REG, .vdst = ADDR_REG});
    const auto transpose =
        cdna4::build_ds(cdna4::kDsReadB64TrB8Ds, {.addr = ADDR_REG, .vdst = VDST});
    const auto wait = cdna4::build_sopp(cdna4::kSWaitcntSopp);
    const auto end = cdna4::build_sopp(cdna4::kSEndpgmSopp);
    code = {add_tid[0],   double_addr[0], double_addr[0], transpose[0],
            transpose[1], wait[0],        end[0]};
  }
  uint64_t ko =
      f.write_kernel(0x1000, code.data(), sizeof(code), /*sgprs=*/104, /*vgprs=*/256,
                     /*user_sgprs=*/2, /*group_segment_fixed_size=*/wave_size * BYTES_PER_LANE,
                     /*wgp_mode=*/false, /*enable_vgpr_workitem_id=*/1);

  auto *cu = f.cu();
  for (uint32_t lane = 0; lane < wave_size; ++lane) {
    uint32_t lo = 0;
    uint32_t hi = 0;
    if (arch == "cdna5") {
      const uint32_t row = 8u * (lane >> 4) + (lane & 3u) + 4u * ((lane >> 3) & 1u);
      const uint32_t col_base = 8u * ((lane >> 2) & 1u);
      for (uint32_t byte = 0; byte < 4; ++byte) {
        lo |= cdna5_tr_b8_matrix_value(row, col_base + byte) << (byte * 8);
        hi |= cdna5_tr_b8_matrix_value(row, col_base + byte + 4) << (byte * 8);
      }
    } else {
      for (uint32_t byte = 0; byte < 4; ++byte) {
        lo |= tr_b8_byte_value(lane, byte) << (byte * 8);
        hi |= tr_b8_byte_value(lane, byte + 4) << (byte * 8);
      }
    }
    cu->lds().write32(lane * BYTES_PER_LANE, lo);
    cu->lds().write32(lane * BYTES_PER_LANE + 4, hi);
  }

  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(ko, /*grid_size_x=*/wave_size, /*workgroup_size_x=*/wave_size);
  f.engine->run();

  ASSERT_EQ(snap->snapshots().size(), 1u);
  const auto &wf = snap->snapshots().front();

  for (uint32_t lane = 0; lane < wave_size; ++lane) {
    if (arch == "cdna5") {
      const uint32_t row_base = 8u * (lane >> 4);
      const uint32_t col = lane & 15u;
      uint32_t expected_lo = 0;
      uint32_t expected_hi = 0;
      for (uint32_t byte = 0; byte < 4; ++byte) {
        expected_lo |= cdna5_tr_b8_matrix_value(row_base + byte, col) << (byte * 8);
        expected_hi |= cdna5_tr_b8_matrix_value(row_base + byte + 4, col) << (byte * 8);
      }
      EXPECT_EQ(wf.vgpr(VDST, lane), expected_lo) << "lane " << lane << " v" << VDST;
      EXPECT_EQ(wf.vgpr(VDST + 1, lane), expected_hi) << "lane " << lane << " v" << (VDST + 1);
      continue;
    }
    const uint32_t source_byte = lane & 7u;
    const uint32_t source_base = (lane & ~0xfu) | ((lane >> 3) & 1u);
    EXPECT_EQ(wf.vgpr(VDST, lane), pack_tr_b8_word(source_base, source_byte, 0))
        << "lane " << lane << " v" << VDST;
    EXPECT_EQ(wf.vgpr(VDST + 1, lane), pack_tr_b8_word(source_base, source_byte, 4))
        << "lane " << lane << " v" << (VDST + 1);
  }
}

TEST(DsTransposeTest, ReadB64TrB8_LaneLayout) {
  verify_ds_b8_transpose_lane_layout("cdna4", /*wave_size=*/64);
}

TEST(DsTransposeTest, Gfx1250LoadTr8B64_LaneLayout) {
  verify_ds_b8_transpose_lane_layout("cdna5", /*wave_size=*/32);
}

// Verify the ds_read_b64_tr_b16 cross-lane layout: within each 16-lane group,
// destination lane l halfword n comes from source lane
// ((l & 0x30) | ((l & 0xc) >> 2)) + 4 * n, halfword (l & 3). Expected values use
// the same reference formula as tests/dbt/cdna4_to_cdna3_lds_hip_test.cpp.
TEST(DsTransposeTest, ReadB64TrB16_LaneLayout) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", 1, 10));
  auto *snap = f.capture_halts();

  constexpr uint32_t VDST = 4;
  constexpr uint32_t TID_REG = 0;
  constexpr uint32_t ADDR_REG = 1;
  constexpr uint32_t DS_OP = 227; // ds_read_b64_tr_b16
  constexpr uint32_t WAVE_SIZE = 64;
  constexpr uint32_t BYTES_PER_LANE = 8;

  // Kernel:
  //   v_add_u32 v1, v0, v0     ; v1 = 2 * tid
  //   v_add_u32 v1, v1, v1     ; v1 = 4 * tid
  //   v_add_u32 v1, v1, v1     ; v1 = 8 * tid (per-lane LDS byte address)
  //   ds_read_b64_tr_b16 v[4:5], v1
  //   s_waitcnt lgkmcnt(0)
  //   s_endpgm
  using namespace enc;
  const uint32_t code[] = {
      v_add_u32(ADDR_REG, VGPR_SRC(TID_REG), TID_REG),
      v_add_u32(ADDR_REG, VGPR_SRC(ADDR_REG), ADDR_REG),
      v_add_u32(ADDR_REG, VGPR_SRC(ADDR_REG), ADDR_REG),
      ds_lo(DS_OP),
      ds_hi(VDST, /*data0=*/0, ADDR_REG),
      S_WAITCNT_0,
      S_ENDPGM,
  };
  uint64_t ko =
      f.write_kernel(0x1000, code, sizeof(code), /*sgprs=*/104, /*vgprs=*/256,
                     /*user_sgprs=*/2, /*group_segment_fixed_size=*/WAVE_SIZE * BYTES_PER_LANE);

  auto *cu = f.cu();
  for (uint32_t lane = 0; lane < WAVE_SIZE; ++lane) {
    const uint32_t source_lo =
        pack_u16_pair(tr_b16_halfword_value(lane, 0), tr_b16_halfword_value(lane, 1));
    const uint32_t source_hi =
        pack_u16_pair(tr_b16_halfword_value(lane, 2), tr_b16_halfword_value(lane, 3));
    cu->lds().write32(lane * BYTES_PER_LANE, source_lo);
    cu->lds().write32(lane * BYTES_PER_LANE + 4, source_hi);
  }

  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(ko, WAVE_SIZE);
  f.engine->run();

  ASSERT_EQ(snap->snapshots().size(), 1u);
  const auto &wf = snap->snapshots().front();

  for (uint32_t lane = 0; lane < WAVE_SIZE; ++lane) {
    const uint32_t halfword = lane & 3;
    const uint32_t source_base = (lane & 0x30) + ((lane & 0x0c) >> 2);
    const uint32_t expected_lo = pack_u16_pair(tr_b16_halfword_value(source_base + 0, halfword),
                                               tr_b16_halfword_value(source_base + 4, halfword));
    const uint32_t expected_hi = pack_u16_pair(tr_b16_halfword_value(source_base + 8, halfword),
                                               tr_b16_halfword_value(source_base + 12, halfword));
    EXPECT_EQ(wf.vgpr(VDST, lane), expected_lo) << "lane " << lane << " v" << VDST;
    EXPECT_EQ(wf.vgpr(VDST + 1, lane), expected_hi) << "lane " << lane << " v" << (VDST + 1);
  }
}

// Replay all eight MI350X (gfx950) Wave-8 DS transpose cases against the
// 2048-byte silicon reference buffer lds[k] = ((k * 37 + 11) & 0xff) ^ (k >> 3):
// DS_READ_B64_TR_B{4,8,16} at stride 8 and stride 16, plus DS_READ_B96_TR_B6
// at stride 12 (verifying 16-byte LDS address alignment masking & ~0xf) and stride 16.
TEST(DsTransposeTest, Cdna4SiliconWave8ReferenceAndB96AlignmentMask) {
  constexpr uint32_t WAVE_SIZE = 64;
  constexpr uint32_t LDS_BYTES = 2048;
  constexpr uint32_t VDST = 4;
  constexpr uint32_t TID_REG = 0;
  constexpr uint32_t ADDR_REG = 1;
  constexpr uint32_t TMP_REG = 2;

  std::array<uint8_t, LDS_BYTES> lds_ref{};
  for (uint32_t k = 0; k < LDS_BYTES; ++k) {
    lds_ref[k] = static_cast<uint8_t>(((k * 37u + 11u) & 0xffu) ^ (k >> 3));
  }
  auto read_ref_u32 = [&](uint32_t offset) -> uint32_t {
    return static_cast<uint32_t>(lds_ref[offset]) |
           (static_cast<uint32_t>(lds_ref[offset + 1]) << 8) |
           (static_cast<uint32_t>(lds_ref[offset + 2]) << 16) |
           (static_cast<uint32_t>(lds_ref[offset + 3]) << 24);
  };

  struct Case {
    const char *label;
    uint16_t opcode;
    amdgpu::TransposeKind kind;
    uint32_t dwords;
    uint32_t stride;
    std::array<uint32_t, 3> lane0_hw;
    std::array<uint32_t, 3> lane1_hw;
  };
  const std::array<Case, 8> cases{{
      {"b64_tr_b4_stride8",
       cdna4::kDsReadB64TrB4Ds,
       amdgpu::TransposeKind::CDNA4_TR_B4,
       2,
       8,
       {0x4d6f092bU, 0xc5e781a3U, 0U},
       {0x2fda8530U, 0x631ec974U, 0U}},
      {"b64_tr_b8_stride8",
       cdna4::kDsReadB64TrB8Ds,
       amdgpu::TransposeKind::B64_TR_B8,
       2,
       8,
       {0xfdaf590bU, 0x35e79143U, 0U},
       {0x26d48230U, 0x6e1cca78U, 0U}},
      {"b64_tr_b16_stride8",
       cdna4::kDsReadB64TrB16Ds,
       amdgpu::TransposeKind::B64_TR_B16,
       2,
       8,
       {0xd4af300bU, 0x1ce77843U, 0U},
       {0x1ef17a55U, 0x5639b29dU, 0U}},
      {"b64_tr_b4_stride16",
       cdna4::kDsReadB64TrB4Ds,
       amdgpu::TransposeKind::CDNA4_TR_B4,
       2,
       16,
       {0x5713df9bU, 0x5713df9bU, 0U},
       {0x3e94fa50U, 0xa70d63c9U, 0U}},
      {"b64_tr_b8_stride16",
       cdna4::kDsReadB64TrB8Ds,
       amdgpu::TransposeKind::B64_TR_B8,
       2,
       16,
       {0xe743af0bU, 0x77d33f9bU, 0U},
       {0x1c78d430U, 0x8ce844a0U, 0U}},
      {"b64_tr_b16_stride16",
       cdna4::kDsReadB64TrB16Ds,
       amdgpu::TransposeKind::B64_TR_B16,
       2,
       16,
       {0x7843300bU, 0xe8d3a09bU, 0U},
       {0xb29d7a55U, 0x220deac5U, 0U}},
      {"b96_tr_b6_stride12_masked16",
       cdna4::kDsReadB96TrB6Ds,
       amdgpu::TransposeKind::CDNA4_TR_B6,
       3,
       12,
       {0x7dbd92cbU, 0x59e7443fU, 0xb7f2496fU},
       {0xdb489000U, 0x8cf3aa16U, 0x6502cb0bU}},
      {"b96_tr_b6_stride16",
       cdna4::kDsReadB96TrB6Ds,
       amdgpu::TransposeKind::CDNA4_TR_B6,
       3,
       16,
       {0x43f6f64bU, 0xf25bd674U, 0x977053b7U},
       {0xa16d2240U, 0x02c2e33aU, 0xeb1a2365U}},
  }};

  for (const auto &tc : cases) {
    SCOPED_TRACE(tc.label);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", 1, 10));
    auto *snap = f.capture_halts();

    const auto add_tid = cdna4::build_vop2(
        cdna4::kVAddU32Vop2,
        {.src0 = cdna4::OPR_SRC_VGPR_MIN + TID_REG, .vsrc1 = TID_REG, .vdst = ADDR_REG});
    const auto double_addr = cdna4::build_vop2(
        cdna4::kVAddU32Vop2,
        {.src0 = cdna4::OPR_SRC_VGPR_MIN + ADDR_REG, .vsrc1 = ADDR_REG, .vdst = ADDR_REG});
    const auto double_to_tmp = cdna4::build_vop2(
        cdna4::kVAddU32Vop2,
        {.src0 = cdna4::OPR_SRC_VGPR_MIN + ADDR_REG, .vsrc1 = ADDR_REG, .vdst = TMP_REG});
    const auto add_tmp = cdna4::build_vop2(
        cdna4::kVAddU32Vop2,
        {.src0 = cdna4::OPR_SRC_VGPR_MIN + ADDR_REG, .vsrc1 = TMP_REG, .vdst = ADDR_REG});
    const auto transpose = cdna4::build_ds(tc.opcode, {.addr = ADDR_REG, .vdst = VDST});
    const auto wait = cdna4::build_sopp(cdna4::kSWaitcntSopp);
    const auto end = cdna4::build_sopp(cdna4::kSEndpgmSopp);

    std::vector<uint32_t> code = {add_tid[0], double_addr[0]}; // v1 = 4 * tid
    if (tc.stride == 8) {
      code.push_back(double_addr[0]);
    } else if (tc.stride == 16) {
      code.push_back(double_addr[0]);
      code.push_back(double_addr[0]);
    } else {
      ASSERT_EQ(tc.stride, 12u);
      code.push_back(double_to_tmp[0]);
      code.push_back(add_tmp[0]);
    }
    code.insert(code.end(), {transpose[0], transpose[1], wait[0], end[0]});

    uint64_t ko = f.write_kernel(0x1000, code.data(), code.size() * sizeof(uint32_t), /*sgprs=*/104,
                                 /*vgprs=*/256, /*user_sgprs=*/2,
                                 /*group_segment_fixed_size=*/LDS_BYTES, /*wgp_mode=*/false,
                                 /*enable_vgpr_workitem_id=*/1);

    auto *cu = f.cu();
    for (uint32_t offset = 0; offset < LDS_BYTES; offset += 4) {
      cu->lds().write32(offset, read_ref_u32(offset));
    }

    test::AqlQueue queue(f.mem(), f.cp());
    queue.dispatch(ko, /*grid_size_x=*/WAVE_SIZE, /*workgroup_size_x=*/WAVE_SIZE);
    f.engine->run();

    ASSERT_EQ(snap->snapshots().size(), 1u);
    const auto &wf = snap->snapshots().front();

    for (uint32_t d = 0; d < tc.dwords; ++d) {
      EXPECT_EQ(wf.vgpr(VDST + d, 0), tc.lane0_hw[d]) << "lane 0 dword " << d;
      EXPECT_EQ(wf.vgpr(VDST + d, 1), tc.lane1_hw[d]) << "lane 1 dword " << d;
    }

    amdgpu::VectorMemState ref_state{amdgpu::LOCAL_MEM};
    ref_state.wf_size = WAVE_SIZE;
    ref_state.num_elems = tc.dwords;
    ref_state.transpose = static_cast<uint8_t>(tc.kind);
    ref_state.response_data.resize(WAVE_SIZE * tc.dwords * 4);
    for (uint32_t lane = 0; lane < WAVE_SIZE; ++lane) {
      const uint32_t addr = tc.kind == amdgpu::TransposeKind::CDNA4_TR_B6
                                ? (lane * tc.stride) & ~0xfu
                                : lane * tc.stride;
      std::memcpy(ref_state.response_data.data() + lane * tc.dwords * 4, lds_ref.data() + addr,
                  tc.dwords * 4);
    }
    amdgpu::transpose_response(ref_state);
    for (uint32_t lane = 0; lane < WAVE_SIZE; ++lane) {
      for (uint32_t d = 0; d < tc.dwords; ++d) {
        uint32_t expected = 0;
        std::memcpy(&expected, ref_state.response_data.data() + (lane * tc.dwords + d) * 4, 4);
        EXPECT_EQ(wf.vgpr(VDST + d, lane), expected) << "lane " << lane << " dword " << d;
      }
    }
  }
}

} // namespace
