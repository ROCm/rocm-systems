// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/register_set.h"
#include "util/result.h"

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace rocjitsu {
class Operand;

namespace waitcheck_detail {
using amdgpu::WaitcntModel;
using amdgpu::WaitCounterKind;
using amdgpu::WaitCounterPolicy;
using amdgpu::WaitFields;

[[nodiscard]] inline util::FailureOr<std::string>
wait_expression(WaitCounterKind counter, uint32_t required_count, rocjitsu::IsaFamily arch) {
  const auto model = amdgpu::waitcnt_model(arch);
  if (model.failed()) {
    return util::Result::failure();
  }
  std::ostringstream os;
  if (amdgpu::uses_legacy_waitcnt(model.value())) {
    switch (counter) {
    case WaitCounterKind::Load:
      os << "s_waitcnt vmcnt(" << required_count << ")";
      return os.str();
    case WaitCounterKind::Ds:
      os << "s_waitcnt lgkmcnt(" << required_count << ")";
      return os.str();
    case WaitCounterKind::Exp:
      os << "s_waitcnt expcnt(" << required_count << ")";
      return os.str();
    case WaitCounterKind::Store:
      if (amdgpu::has_legacy_vscnt(model.value())) {
        os << "s_waitcnt_vscnt null, " << required_count;
        return os.str();
      }
      break;
    default:
      break;
    }
  }
  if (counter == WaitCounterKind::X) {
    os << "s_wait_xcnt " << required_count;
  } else if (counter == WaitCounterKind::VmVsrc || counter == WaitCounterKind::VaVdst) {
    os << (amdgpu::has_legacy_vscnt(model.value()) ? "s_waitcnt_depctr " : "s_wait_alu ")
       << (counter == WaitCounterKind::VmVsrc ? "depctr_vm_vsrc(" : "depctr_va_vdst(")
       << required_count << ")";
  } else {
    os << "s_wait_" << amdgpu::wait_counter_name(counter) << ' ' << required_count;
  }
  return os.str();
}

inline constexpr size_t kCounterCount = amdgpu::kWaitCounterCount;

enum class WaitEventKind {
  Unknown,
  VmemNoSamplerLoad,
  FlatLoad,
  VmemStore,
  FlatStore,
  Ds,
  Gds,
  Smem,
  Sample,
  Bvh,
  Export,
  SccWrite,
  SqMessage,
  GlobalInv,
  GlobalWb,
  LdsDirect,
  AsyncLdsLoad,
  AsyncLdsStore,
  AsyncBarrier,
  TensorLdsLoad,
  TensorLdsStore,
  ExportMrt,
  ExportZ,
  ExportPosition,
  ExportPrimitive,
  ExportDualSourceBlend,
  Gfx10ScalarSource,
  ValuCore,
  ValuDp,
  ValuMatrix,
  ValuTrans,
  Count,
};

inline constexpr size_t kWaitEventKindCount = static_cast<size_t>(WaitEventKind::Count);
inline constexpr uint8_t kNoPendingEventAge = std::numeric_limits<uint8_t>::max();

enum class TrackedRegisterSource {
  None,
  Defs,
  Uses,
  VectorUses,
  VectorDefs,
  StoreDataUses,
};

struct ClassifiedEvent {
  constexpr ClassifiedEvent(WaitCounterKind counter = WaitCounterKind::Load,
                            WaitEventKind kind = WaitEventKind::Unknown,
                            TrackedRegisterSource registers = TrackedRegisterSource::Defs,
                            bool check_uses = true, bool check_defs = true,
                            bool check_exec_defs = false,
                            std::optional<RegisterRef> special_reg = std::nullopt,
                            std::optional<int64_t> barrier_id = std::nullopt,
                            bool check_memory_order = false, bool check_program_end = false,
                            bool check_counter_parity_order = false)
      : counter(counter), kind(kind), registers(registers), check_uses(check_uses),
        check_defs(check_defs), check_exec_defs(check_exec_defs), special_reg(special_reg),
        barrier_id(barrier_id), check_memory_order(check_memory_order),
        check_program_end(check_program_end),
        check_counter_parity_order(check_counter_parity_order) {}

  WaitCounterKind counter = WaitCounterKind::Load;
  WaitEventKind kind = WaitEventKind::Unknown;
  TrackedRegisterSource registers = TrackedRegisterSource::Defs;
  bool check_uses = true;
  bool check_defs = true;
  bool check_exec_defs = false;
  std::optional<RegisterRef> special_reg;
  std::optional<int64_t> barrier_id;
  bool check_memory_order = false;
  bool check_program_end = false;
  bool check_counter_parity_order = false;
  // May use ordinary VMEM writeback while keeping the sample's counter order.
  bool point_sample_accel = false;
  // An allocation-dependent issue can produce a result without guaranteeing
  // a younger position for older events on every path.
  bool conditional_issue = false;

  // An operandless cache operation may apply to the entire wave. Keep the
  // issue position and all dependencies except its implicit EXEC read.
  void assume_gfx101x_scalar_invalidations(const Instruction &inst);

  [[nodiscard]] bool requires_expert_scheduling() const {
    return (counter == WaitCounterKind::VmVsrc && kind != WaitEventKind::Gfx10ScalarSource) ||
           counter == WaitCounterKind::VaVdst;
  }
};

// Physical operand starts of a dense WMMA using eight VGPRs per tuple.
// An unknown destination cannot establish an independent WMMA issue.
struct DenseWmmaOperands {
  uint16_t destination = UINT16_MAX;
  std::array<uint16_t, 3> sources{UINT16_MAX, UINT16_MAX, UINT16_MAX};

  [[nodiscard]] bool independent(const DenseWmmaOperands &other) const;
  bool operator==(const DenseWmmaOperands &) const = default;
};

// ISA classification and wait-field decoding have no pending-state or CFG
// dependencies. The checker composes these policies with its dataflow state.
// Each fallible entry point independently rejects unsupported architectures.
// Successful empty optionals/vectors represent absent counters, waits, or events.
struct WaitcheckTarget : WaitCounterPolicy {
  [[nodiscard]] static uint8_t legacy_scratch_halves(const Operand *operand);

  [[nodiscard]] static std::optional<RegisterRef> register_operand(const Operand &operand,
                                                                   rocjitsu::IsaFamily arch);
  [[nodiscard]] static std::optional<RegisterRef>
  source_register(const Instruction &inst, int index, rocjitsu::IsaFamily arch);
  static void add_cross_bank_use(RegisterSet &uses, RegisterRef ref, const Instruction &inst,
                                 rocjitsu::IsaFamily arch);

  // Direct LDS and interpolation instructions carry encoded waits. RDNA1
  // also releases captured scalar sources without an encoded field.
  [[nodiscard]] static bool may_apply_embedded_wait(const Instruction &inst, IsaFamily arch) {
    return arch == IsaFamily::Rdna1 || inst.is_interpolation() || is_dsdir(inst);
  }

  [[nodiscard]] static util::FailureOr<std::optional<WaitFields>>
  embedded_wait_fields(const Instruction &inst, rocjitsu::IsaFamily arch);

  [[nodiscard]] static bool releases_gfx10_scalar_sources(const Instruction &inst,
                                                          rocjitsu::IsaFamily arch);
  [[nodiscard]] static std::optional<ClassifiedEvent> gfx10_scalar_source(const Instruction &inst,
                                                                          rocjitsu::IsaFamily arch);
  [[nodiscard]] static std::optional<WaitEventKind> expert_valu_kind(const Instruction &inst,
                                                                     rocjitsu::IsaFamily arch);
  [[nodiscard]] static bool expert_valu_issues_without_active_lanes(const Instruction &inst,
                                                                    const RegisterSet &defs,
                                                                    rocjitsu::IsaFamily arch,
                                                                    uint32_t wave_size);
  // Whether one VA_VDST position of this issue must retire after every older VALU.
  [[nodiscard]] static bool ordered_xdl(const Instruction &inst, WaitEventKind kind,
                                        rj_code_target_id_t target, uint32_t wave_size);
  [[nodiscard]] static DenseWmmaOperands dense_wmma_operands(const Instruction &inst,
                                                             uint8_t vgpr_msb, uint32_t allocated);
  // An ordered WMMA extends its progress guarantee to older VALUs.
  // Core events already count every younger core position in their FIFO.
  [[nodiscard]] static constexpr bool inherits_wmma_window(WaitEventKind kind) {
    return kind == WaitEventKind::ValuTrans || kind == WaitEventKind::ValuDp;
  }
  // The longest documented WMMA-to-VALU overlap window across CDNA5 targets.
  [[nodiscard]] static uint8_t
  wmma_valu_wait_states(const Instruction &inst, rocjitsu::IsaFamily arch,
                        rj_code_target_id_t target = ROCJITSU_CODE_TARGET_INVALID);
  // While the WMMA remains pending, so do its younger matrix positions
  // and any younger core positions beyond its overlap window. These count
  // separately from the WMMA's own VA_VDST position.
  [[nodiscard]] static constexpr uint64_t wmma_core_wait_bound(uint64_t younger_core,
                                                               uint8_t window) {
    return window && younger_core > window ? younger_core - window : 0;
  }
  // A direct SALU read of this wave32 gfx1250 core result proves delivery.
  [[nodiscard]] static std::optional<uint8_t> core_scalar_result(const Instruction &inst,
                                                                 uint32_t allocated_sgprs);
  [[nodiscard]] static bool consumes_core_scalar_result(const Instruction &inst,
                                                        std::optional<uint8_t> &result);
  [[nodiscard]] static bool checks_scalar_source(WaitEventKind kind, const Instruction &inst);

  [[nodiscard]] static bool vm_vsrc_event_implied_by_wait(WaitEventKind kind,
                                                          WaitCounterKind counter);

  [[nodiscard]] static std::optional<WaitEventKind>
  normalized_hardware_event_kind(WaitCounterKind counter, WaitEventKind kind, WaitcntModel model);

  // Completion order is independent from register writeback order.
  [[nodiscard]] static std::optional<uint32_t> completion_order_kind(WaitCounterKind counter,
                                                                     WaitEventKind kind,
                                                                     rocjitsu::IsaFamily arch,
                                                                     bool ordered_vmcnt = false);

  [[nodiscard]] static bool flat_issues_both_counters(rocjitsu::IsaFamily arch);

  [[nodiscard]] static uint32_t issue_units(const Instruction &inst, const ClassifiedEvent &event,
                                            rocjitsu::IsaFamily arch);

  [[nodiscard]] static bool is_xcnt_vmem_kind(WaitEventKind kind);
  [[nodiscard]] static bool is_async_transfer_kind(WaitEventKind kind);

  [[nodiscard]] static bool is_xcnt_drain(const Instruction &inst);

  [[nodiscard]] static std::optional<int64_t> first_barrier_id(const Instruction &inst);

  [[nodiscard]] static bool is_cdna_lds_dma_load(const Instruction &inst, rocjitsu::IsaFamily arch);

  [[nodiscard]] static std::optional<uint32_t> vinterp_wait_exp(const Instruction &inst);

  [[nodiscard]] static bool is_dsdir(const Instruction &inst) {
    return inst.amdgpu_memory_addressing() == amdgpu::MemoryAddressing::DirectLds;
  }

  // GFX11 WAITVDST and GFX12 WAIT_VA_VDST share bits 16-19.
  [[nodiscard]] static std::optional<uint32_t> dsdir_wait_va_vdst(const Instruction &inst);

  // WAIT_VM_VSRC exists only on GFX12; bit 23 is reserved on GFX11.
  [[nodiscard]] static std::optional<uint32_t> dsdir_wait_vm_vsrc(const Instruction &inst);

  [[nodiscard]] static bool is_scalar_memory_op(const Instruction &inst);

  [[nodiscard]] static bool is_vmem_store(const Instruction &inst);

  [[nodiscard]] static bool is_vmem_atomic(const Instruction &inst);

  [[nodiscard]] static bool is_image_atomic(const Instruction &inst);

  [[nodiscard]] static bool uses_ds_wait_counter(const Instruction &inst);

  [[nodiscard]] static bool is_scalar_prefetch(const Instruction &inst);

  [[nodiscard]] static bool is_async_lds_load(const Instruction &inst);

  [[nodiscard]] static bool is_async_lds_store(const Instruction &inst);

  [[nodiscard]] static bool is_tensor_lds_load(const Instruction &inst);

  [[nodiscard]] static bool is_tensor_lds_store(const Instruction &inst);

  // Both tensor directions have one completion event without a register result.
  [[nodiscard]] static const ClassifiedEvent *tensor_access(const Instruction &inst);

  [[nodiscard]] static util::FailureOr<std::vector<ClassifiedEvent>>
  classify_events(const Instruction &inst, rocjitsu::IsaFamily arch, bool include_expert = true);

  // Runtime issuers retain the output storage between instructions.
  [[nodiscard]] static util::Result classify_events_into(const Instruction &inst,
                                                         rocjitsu::IsaFamily arch,
                                                         std::vector<ClassifiedEvent> &events,
                                                         bool include_expert = true);

private:
  static util::Result classify_memory_events_into(const Instruction &inst, rocjitsu::IsaFamily arch,
                                                  std::vector<ClassifiedEvent> &events,
                                                  bool include_expert);
};

} // namespace waitcheck_detail
} // namespace rocjitsu
