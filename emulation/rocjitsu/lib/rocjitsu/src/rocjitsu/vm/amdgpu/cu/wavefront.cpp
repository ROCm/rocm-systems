// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"

#include "rocjitsu/isa/arch/amdgpu/generated/shared/isa_properties.h"
#include "rocjitsu/isa/arch/amdgpu/shared/instruction_encoding.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"
#include "rocjitsu/vm/amdgpu/hsa_clock.h"
#include "rocjitsu/vm/amdgpu/pm4/pm4.h"

#include <algorithm>

namespace rocjitsu {
namespace amdgpu {

Wavefront::Wavefront(ComputeUnitCore &cu, uint32_t wf_id, uint32_t default_wf_size,
                     uint32_t max_wf_size, uint32_t max_sgprs, uint32_t max_vgprs,
                     bool mode_has_gpr_idx_en)
    : cu_(cu), cu_view_(cu, *this), wf_id_(wf_id),
      valu_destination_check_(valu_destination_check(cu.arch())), wf_size_(default_wf_size),
      default_wf_size_(default_wf_size), max_wf_size_(max_wf_size), max_sgprs_(max_sgprs),
      max_vgprs_(max_vgprs), mode_has_gpr_idx_en_(mode_has_gpr_idx_en),
      memory_wait_checks_enabled_(cu.config().memory_wait_checks_enabled()) {}

bool Wavefront::valu_destinations_allocated(const Instruction &inst) const {
  for (int i = 0; i < inst.num_dst_operands(); ++i) {
    const auto *op = inst.dst_operand(i);
    // The decoded VGPR identity matches the register reference of every operand
    // that has a width, without the virtual lookup. A zero-width operand names no
    // register, so it keeps the lookup below.
    if (const auto reg = op->decoded_vgpr(); reg && op->size_bits() != 0) {
      const bool acc = reg->index >= ACC_VGPR_OFFSET;
      const uint32_t start =
          acc ? reg->index : apply_gpr_idx(*this, reg->index, op->vgpr_msb_role());
      if (!vgpr_bank(acc).contains(start, reg->width)) {
        return false;
      }
      continue;
    }
    const auto ref = op->to_register_ref();
    if (ref && ref->cls == RegClass::SGPR && inst.num_dst_operands() > 1 &&
        exceeds_rounded_sgpr_allocation(ref->index, ref->width)) {
      return false;
    }
    if (!ref || (ref->cls != RegClass::VGPR && ref->cls != RegClass::ACC_VGPR)) {
      continue;
    }
    const bool acc = ref->cls == RegClass::ACC_VGPR;
    const uint32_t start =
        acc ? ACC_VGPR_OFFSET + ref->index : apply_gpr_idx(*this, ref->index, op->vgpr_msb_role());
    if (!vgpr_bank(acc).contains(start, ref->width)) {
      return false;
    }
  }
  return true;
}

bool Wavefront::memory_destination_out_of_range(const Instruction &inst) const {
  const auto arch = cu_.arch();
  // On GFX11 a nullified FLAT result follows the empty-EXEC issue rule.
  if ((arch == IsaFamily::Rdna3 || arch == IsaFamily::Rdna3_5) &&
      inst.amdgpu_memory_addressing() == MemoryAddressing::Flat) {
    return !vgpr_destinations_allocated(inst);
  }
  // The functional memory path nullifies the whole returned tuple outside
  // the dispatched allocation. Use that same extent before issuing wait tokens.
  // Generated DS, FLAT, GLOBAL, SCRATCH, and BUFFER loads and returning atomics
  // do not always carry SIMPLE_MEMORY_RESULT. They still nullify an
  // unallocated result before reading any address or payload operand.
  const auto mnemonic = inst.mnemonic();
  const bool buffer_load =
      mnemonic.starts_with("buffer_load_") || mnemonic.starts_with("tbuffer_load_");
  // Block loads select destinations one dword at a time through M0. An
  // unallocated trailing word does not nullify the earlier selected words.
  const bool global_or_scratch_load =
      (mnemonic.starts_with("global_load_") || mnemonic.starts_with("scratch_load_")) &&
      !mnemonic.ends_with("_block");
  if ((arch == rocjitsu::IsaFamily::Cdna5 || arch == rocjitsu::IsaFamily::Rdna4) &&
      ((inst.flags() & SIMPLE_MEMORY_RESULT) ||
       (inst.is_memory_op() && (mnemonic.starts_with("ds_") || mnemonic.starts_with("flat_") ||
                                global_or_scratch_load || mnemonic.starts_with("global_atomic_") ||
                                mnemonic.starts_with("buffer_atomic_") || buffer_load)))) {
    const auto &allocation = vgpr_alloc();
    RegisterModifiers modifiers;
    inst.amdgpu_register_modifiers(modifiers);
    for (int i = 0; i < inst.num_dst_operands(); ++i) {
      const auto *dst = inst.dst_operand(i);
      if (const auto reg = dst->decoded_vgpr()) {
        const auto bank =
            arch == rocjitsu::IsaFamily::Cdna5 ? vgpr_msb_for_role(dst->vgpr_msb_role()) : 0;
        const uint32_t data_width = wf_size() == 64 && (inst.flags() & COMPACT_WAVE64_MEMORY_RESULT)
                                        ? std::max(1u, uint32_t{reg->width} / 2)
                                        : reg->width;
        const uint32_t width = data_width + (buffer_load && modifiers.buffer_tfe);
        if (!allocation.contains(allocation.base + reg->index + bank * 256u, width)) {
          return true;
        }
      }
    }
    return false;
  }
  if (arch != rocjitsu::IsaFamily::Cdna2 && arch != rocjitsu::IsaFamily::Cdna3 &&
      arch != rocjitsu::IsaFamily::Cdna4) {
    return false;
  }
  for (int i = 0; i < inst.num_dst_operands(); ++i) {
    const auto reg = inst.dst_operand(i)->decoded_vgpr();
    if (reg && !unified_vgpr_range_is_allocated(reg->index, reg->width)) {
      return true;
    }
  }
  return false;
}

void Wavefront::set_process_id(uint32_t id, ProcessIdentityKind kind) {
  process_id_ = id;
  if (const auto apertures = cu_.resolve_shader_apertures(id, kind)) {
    set_apertures(apertures->shared_base, apertures->shared_limit, apertures->private_base,
                  apertures->private_limit, /*override_launch=*/true);
  } else {
    cu_.report_unresolved_apertures(id, kind);
  }
}

void Wavefront::update_state_counts(WfState previous) {
  if (!activity_tracked_) {
    return;
  }
  const bool was_active = previous != WfState::HALTED;
  const bool was_waiting = was_active && previous != WfState::RUNNING;
  const bool waiting = !is_halted() && state_ != WfState::RUNNING;
  if (waiting && !was_waiting) {
    ++cu_.waiting_wfs_;
  } else if (was_waiting && !waiting) {
    assert(cu_.waiting_wfs_ != 0 && "waiting wave count underflow");
    --cu_.waiting_wfs_;
  }
  if (was_active != !is_halted()) {
    update_activity_counts(was_active, was_active && !debug_paused());
  }
}

void Wavefront::update_activity_counts(bool was_active, bool was_runnable) {
  if (!activity_tracked_) {
    return;
  }
  const bool active = !is_halted();
  const bool runnable = active && !debug_paused();
  if (active != was_active) {
    if (active) {
      cu_.active_slot_limit_ = std::max(cu_.active_slot_limit_, wf_id_ + 1);
    } else if (wf_id_ + 1 == cu_.active_slot_limit_) {
      while (cu_.active_slot_limit_ != 0) {
        const auto &last = cu_.wfs_[cu_.active_slot_limit_ - 1];
        if (last && !last->is_halted()) {
          break;
        }
        --cu_.active_slot_limit_;
      }
    }
  }
  const uint64_t delta = (uint64_t(active) - uint64_t(was_active)) +
                         ((uint64_t(runnable) - uint64_t(was_runnable)) << 32);
  const uint64_t previous = cu_.wave_activity_.fetch_add(delta, std::memory_order_release);
  assert((active || !was_active || static_cast<uint32_t>(previous) != 0) &&
         "active wave count underflow");
  assert((runnable || !was_runnable || (previous >> 32) != 0) && "runnable wave count underflow");
  (void)previous;
}

bool Wavefront::issue_cycle_idle() const {
  if (fatal_halt_pending() || waitcnt_satisfied() || ending_drained()) {
    return false;
  }
  switch (state_) {
  case WfState::EXPORT_WAIT:
  case WfState::PARAM_WAIT:
  case WfState::MEMORY_TRAP:
  case WfState::GWS_WAIT:
    return false;
  case WfState::RUNNING:
    // The issue loop cancels the sleep of a wave the debugger single-steps.
    return debug_paused() || !single_step_ || sleep_cycles_ == 0;
  default:
    return true;
  }
}

void Wavefront::skip_idle_sleep(uint64_t first_cycle, uint64_t last_cycle) {
  assert(issue_cycle_idle() && "skipping sleep in cycles that would change the wave");
  if (state_ != WfState::RUNNING || debug_paused() || sleep_cycles_ == 0 ||
      sleep_cycles_ == kSleepForever) {
    return;
  }
  const uint64_t burning_from = std::max(first_cycle, nop_ready_cycle_);
  const uint64_t burnt = burning_from > last_cycle ? 0 : last_cycle - burning_from + 1;
  sleep_cycles_ -= static_cast<uint32_t>(std::min<uint64_t>(sleep_cycles_, burnt));
}

ShaderExportIssue Wavefront::shader_export_issue(const ShaderExportOperands &operands) const {
  // GFX11.5 section 3.2.3: only DONE or POS0 can issue at zero EXEC.
  if (skips_exports() ||
      (!exec() && !operands.done && operands.target != ShaderExportOperands::kFirstPosition)) {
    return ShaderExportIssue::Skip;
  }
  return export_ready() ? ShaderExportIssue::Accept : ShaderExportIssue::WaitForReady;
}

bool Wavefront::shader_export_blocked(const RegisterModifiers &modifiers) const {
  if (modifiers.shader_export) {
    return shader_export_issue(*modifiers.shader_export) != ShaderExportIssue::Accept;
  }
  return modifiers.gfx10_export && skips_exports();
}

bool Wavefront::export_shader_data(const ShaderExportOperands &operands) {
  switch (shader_export_issue(operands)) {
  case ShaderExportIssue::Skip:
    return true;
  case ShaderExportIssue::WaitForReady:
    set_state(WfState::EXPORT_WAIT);
    return false;
  case ShaderExportIssue::Accept:
    break;
  }

  const uint64_t lanes = operands.source_lanes(exec());
  const uint8_t row = operands.row_from_m0 ? static_cast<uint8_t>(m0()) : 0;
  auto previous = std::ranges::find_if(shader_exports_, [&](const ShaderExportRow &entry) {
    return entry.target == operands.target && entry.row == row;
  });
  auto &output = previous == shader_exports_.end() ? shader_exports_.emplace_back() : *previous;
  output = {operands.target, row, operands.components, operands.done, lanes};
  RegisterAccess regs(*this);
  operands.for_each_source(num_vgprs(), [&](unsigned channel, uint16_t source) {
    for (uint64_t pending = lanes; pending; pending &= pending - 1) {
      const unsigned lane = std::countr_zero(pending);
      output.values[lane][channel] = regs.read_vgpr(vgpr_alloc().base + source, lane);
    }
  });
  if (operands.done) {
    set_status_raw(status_raw() & ~(1u << 27)); // MUST_EXPORT
  }
  return true;
}

void Wavefront::set_in_trap_handler(bool value) {
  if (in_trap_handler_ == value) {
    return;
  }
  const bool was_runnable = !is_halted() && !debug_paused();
  if (!value && trap_resume_exec_edited_) {
    set_exec(trap_saved_exec_);
  }
  trap_resume_exec_edited_ = false;
  in_trap_handler_ = value;
  status_raw_ = value ? status_raw_ | kStatusPrivMask
                      : (status_raw_ & ~kStatusPrivMask) | (trap_saved_status_ & kStatusPrivMask);
  if (was_runnable != (!is_halted() && !debug_paused())) {
    update_activity_counts(!is_halted(), was_runnable);
  }
}

void Wavefront::return_from_trap() {
  set_in_trap_handler(false);
  set_status_raw(status_raw() & ~kStatusPrivMask);
}

bool Wavefront::uses_separate_trap_ctrl() const {
  return isa_properties(cu_.arch()).wave_state_layout != WaveStateLayout::Legacy;
}

Wavefront::ValuDestinationCheck Wavefront::valu_destination_check(IsaFamily arch) {
  switch (arch) {
  case IsaFamily::Cdna1:
  case IsaFamily::Cdna3:
  case IsaFamily::Cdna4:
    return ValuDestinationCheck::All;
  case IsaFamily::Rdna1:
  case IsaFamily::Rdna2:
  case IsaFamily::Rdna3_5:
    return ValuDestinationCheck::Vgpr;
  default:
    return ValuDestinationCheck::None;
  }
}

bool Wavefront::vgpr_destinations_allocated(const Instruction &inst) const {
  return RegisterAccess(*this).vgpr_results_fit_allocation(inst);
}

uint64_t Wavefront::memory_exec(const Instruction &inst) const {
  if (inst.flags() & FIRST_ACTIVE_MEMORY_LANE) {
    if (cu_.arch() == rocjitsu::IsaFamily::Rdna3_5 && !vgpr_destinations_allocated(inst)) {
      return 0;
    }
    const uint64_t active = exec();
    return active & -active;
  }
  if ((cu_.arch() == rocjitsu::IsaFamily::Rdna1 || cu_.arch() == rocjitsu::IsaFamily::Rdna2) &&
      (inst.flags() & (VMEM | LDS)) && !vgpr_destinations_allocated(inst)) {
    return 0;
  }
  return exec();
}

void Wavefront::observe_lds_direct_read(uint32_t address, uint32_t bytes, uint32_t lane) const {
  record_lds_source_read(address, bytes);
  cu_.plugin_group().onAmdgpuLdsDirectRead(*this, address, bytes, lane);
}

bool Wavefront::has_gpu_memory() const { return cu_.memory() != nullptr; }

uint64_t Wavefront::shader_cycles() const { return cu_.cycle_count(); }

uint64_t Wavefront::realtime_clock() const {
  return gpu_clock_from_ns(realtime_timestamp(), gpu_clock_mhz(cu_.arch()));
}

uint64_t Wavefront::realtime_timestamp() const {
  if (use_system_clock_) {
    return hsa_system_timestamp();
  }
  return cu_.model_realtime_timestamp() / (simdojo::TICKS_PER_SECOND / 1'000'000'000);
}

std::optional<GpuVmAccess> Wavefront::snapshot_vm_access() const {
  if (vm_access_) {
    return vm_access_->value;
  }
  GpuVm *gpu_vm = cu_.gpu_vm();
  if (gpu_vm == nullptr) {
    return std::nullopt;
  }
  std::optional<GpuVmAccess> access =
      address_space_ ? gpu_vm->snapshot(address_space_) : gpu_vm->snapshot_vmid(process_id_);
  return access && same_execution_root(*access) ? std::move(access) : std::nullopt;
}

VmAccessOutcome Wavefront::read_gpu_memory(uint64_t addr, std::span<uint8_t> dst) const {
  assert(has_gpu_memory());
  if (address_space_ || process_id_ != 0) {
    if (vm_access_) {
      return vm_access_->value.read(
          addr, std::span<std::byte>(reinterpret_cast<std::byte *>(dst.data()), dst.size()));
    }
    const std::optional<GpuVmAccess> access = snapshot_vm_access();
    if (!access) {
      return VmAccessOutcome::Faulted;
    }
    return access->read(
        addr, std::span<std::byte>(reinterpret_cast<std::byte *>(dst.data()), dst.size()));
  }
  cu_.memory()->read_block(addr, dst);
  return VmAccessOutcome::Complete;
}

VmAccessOutcome Wavefront::write_gpu_memory(uint64_t addr, std::span<const uint8_t> src) {
  assert(has_gpu_memory());
  if (address_space_ || process_id_ != 0) {
    if (vm_access_) {
      return vm_access_->value.write(
          addr,
          std::span<const std::byte>(reinterpret_cast<const std::byte *>(src.data()), src.size()));
    }
    const std::optional<GpuVmAccess> access = snapshot_vm_access();
    if (!access) {
      return VmAccessOutcome::Faulted;
    }
    return access->write(addr, std::span<const std::byte>(
                                   reinterpret_cast<const std::byte *>(src.data()), src.size()));
  }
  cu_.memory()->write_block(addr, src);
  return VmAccessOutcome::Complete;
}

void Wavefront::barrier_init(int32_t barrier_id, uint32_t member_count) {
  cu_.named_barrier_init(*this, barrier_id, member_count);
}

void Wavefront::barrier_join(int32_t barrier_id) { cu_.named_barrier_join(*this, barrier_id); }

bool Wavefront::barrier_signal(int32_t barrier_id, uint32_t member_count) {
  return cu_.barrier_signal(*this, barrier_id, member_count);
}

uint32_t Wavefront::barrier_state(int32_t barrier_id) const {
  return cu_.barrier_state(*this, barrier_id);
}

void Wavefront::restore_rdna4_checkpoint_barriers(uint8_t complete_mask, uint8_t waiting) {
  barrier_complete_[kWorkgroupBarrierBit] = (complete_mask & 1u) != 0;
  barrier_complete_[kWorkgroupTrapBarrierBit] = (complete_mask & 2u) != 0;
  if (waiting) {
    waiting_barrier_bit_ = waiting;
    set_state(WfState::BARRIER);
  }
}

bool Wavefront::workgroup_barrier_complete() const {
  return barrier_complete_[kWorkgroupBarrierBit];
}

bool Wavefront::trap_barrier_complete() const {
  return barrier_complete_[kWorkgroupTrapBarrierBit];
}

void Wavefront::set_workgroup_barrier_complete(bool complete) {
  barrier_complete_[kWorkgroupBarrierBit] = complete;
}

void Wavefront::barrier_wait(int32_t barrier_id) { cu_.barrier_wait(*this, barrier_id); }

bool Wavefront::barrier_leave() { return cu_.named_barrier_leave(*this); }

void Wavefront::gws_init(uint32_t rid, uint32_t count) { cu_.gws_init(*this, rid, count); }

void Wavefront::gws_barrier_arrive(uint32_t rid, uint32_t count) {
  cu_.gws_barrier_arrive(*this, rid, count);
}

void Wavefront::gws_sema_v(uint32_t rid) { cu_.gws_sema_v(*this, rid); }

void Wavefront::gws_sema_p(uint32_t rid) { cu_.gws_sema_p(*this, rid); }

void Wavefront::gws_sema_br(uint32_t rid, uint32_t count) { cu_.gws_sema_br(*this, rid, count); }

void Wavefront::gws_sema_release_all(uint32_t rid) { cu_.gws_sema_release_all(*this, rid); }

bool Wavefront::fail_pm4_submission() {
  if (!pm4_failure_) {
    return false;
  }
  pm4_failure_->fail();
  return true;
}

void Wavefront::end_ordered_ps(uint32_t instruction_size) {
  if (!wait_counters_.empty()) {
    set_wait_all();
    // Retry the message at this PC after the implicit waits have completed.
    pc -= instruction_size;
    return;
  }
  if (!cu_.handle_sendmsg(*this, 7)) { // MSG_ORDERED_PS_DONE
    report_instruction_execution_error(InstructionExecutionError::MissingExecutionBackend);
    return;
  }
  end(EndReason::OrderedPsDone);
}

void Wavefront::halt(CpCompletionNotice notice) {
  // Observer snapshots are not instruction-side register consumers.
  // s_endpgm terminates the wave, frees its resources, and notifies the CP as one
  // action, mirroring hardware. Order matters:
  //   (1) fire the halt hook while registers are still live so observers snapshot
  //       final state before it is freed,
  //   (2) free SGPR/VGPR and reset the slot (sets state HALTED); capture the WG ids
  //       first because reset() zeroes them,
  //   (3) notify the CU/CP of workgroup completion. Freeing before release_wf keeps
  //       has_active_wfs() accurate so the last wave triggers LDS reclaim.
  // The halt hook also completes race events before release_wf can resolve a barrier.
  cu_.plugin_group().onAmdgpuWavefrontHalted(*this);
  const uint32_t dispatch_id = dispatch_id_;
  const uint32_t wg_id = wg_id_;
  cu_.free_wavefront_resources(*this);
  cu_.release_wf(dispatch_id, wg_id, notice);
}

void Wavefront::release_wait_counter(WaitCounterType type) {
  wait_counters_.decrement(type);
  if (state_ == WfState::WAITCNT && wait_satisfied()) {
    set_state(WfState::RUNNING);
  }
  if (state_ == WfState::ENDING && wait_counters_.empty()) {
    halt();
  }
}

} // namespace amdgpu
} // namespace rocjitsu
