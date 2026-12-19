// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rj_arith/detail/rj_arith_scalar.h"
#include "rocjitsu/isa/arch/amdgpu/shared/accvgpr_layout.h"
#include "rocjitsu/isa/arch/amdgpu/shared/flat_address.h"
#include "rocjitsu/isa/arch/amdgpu/shared/register_modifiers.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/isa_traits.h"

#include "rocjitsu/vm/amdgpu/gpu_vm.h"

#include "rocjitsu/code/analysis/waitcheck/target.h"
#include "rocjitsu/vm/amdgpu/aql/aql_packet_types.h"
#include "rocjitsu/vm/amdgpu/cu/async_scoreboard.h"
#include "rocjitsu/vm/amdgpu/cu/mma_admission.h"

#include "rocjitsu/isa/arch/amdgpu/cdna3/sgpr_layout.h"
#include "rocjitsu/isa/arch/amdgpu/cdna4/isa.h"
#include "rocjitsu/isa/arch/amdgpu/cdna5/isa.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/shared/isa_properties.h"
#include "rocjitsu/isa/arch/amdgpu/shared/alu_exceptions.h"
#include "rocjitsu/isa/arch/amdgpu/shared/ds_transpose.h"
#include "rocjitsu/isa/arch/amdgpu/shared/machine_insts_scalar.h"
#include "rocjitsu/isa/arch/amdgpu/shared/memory_issue.h"
#include "rocjitsu/isa/arch/amdgpu/shared/rj_arith_dense_matrix_exec.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_read.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_static_resolve.h"
#include "rocjitsu/isa/arch/amdgpu/shared/tensor_dma.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/target_registry.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit_isa.h"
#include "rocjitsu/vm/amdgpu/cu/hwreg.h"
#include "rocjitsu/vm/amdgpu/cu/instruction_timing.h"
#include "rocjitsu/vm/amdgpu/cu/matrix_coexecution.h"
#include "rocjitsu/vm/amdgpu/cu/mem_state.h"
#include "rocjitsu/vm/amdgpu/cu/memory_wait_scoreboard.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/texel_byte_range.h"
#include "rocjitsu/vm/plugins/execution_plugin.h"
#include "rocjitsu/vm/plugins/memory_access_observation.h"
#include "simdojo/sim/simulation.h"
#include "util/bit.h"
#include "util/log.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <format>
#include <ios>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace rocjitsu {
namespace amdgpu {

bool InstructionComputeUnitView::shader_export_ready() const {
  return static_cast<bool>(raw_cu().shader_export_handler_);
}

void InstructionComputeUnitView::export_shader_outputs(Wavefront &wf, uint8_t target,
                                                       uint8_t enabled, bool compressed,
                                                       bool valid_mask, bool done,
                                                       const std::array<uint8_t, 4> &sources) {
  // RDNA1/2 SKIP_EXPORT suppresses exports from vertex waves without storage.
  if (wf.status_raw() & (1u << 18)) {
    return;
  }
  const Gfx10ShaderExportOperands operands{target, enabled, compressed, sources};
  if (!operands.valid()) {
    wf.report_instruction_execution_error(InstructionExecutionError::InvalidInstructionEncoding);
    return;
  }
  const auto &handler = raw_cu().shader_export_handler_;
  if (!handler) {
    wf.report_instruction_execution_error(InstructionExecutionError::UnimplementedInstruction);
    return;
  }
  ShaderExport packet{target, enabled, compressed, valid_mask, done, wf.exec()};
  RegisterAccess regs(wf);
  operands.for_each_source(wf.num_vgprs(), [&](unsigned channel, unsigned source) {
    const uint32_t reg = wf.vgpr_alloc().base + source;
    for (uint32_t lane = 0; lane < wf.wf_size(); ++lane) {
      if (!(packet.lanes & (uint64_t{1} << lane))) {
        continue;
      }
      const uint32_t value = regs.read_vgpr(reg, lane);
      packet.values[lane][channel] = compressed ? (value & 0xffffu) : value;
      if (compressed) {
        packet.values[lane][channel + 1] = value >> 16;
      }
    }
  });
  handler(wf, packet);
}

simdojo::Tick InstructionComputeUnitView::simulation_tick() const {
  const auto *sim = engine();
  return sim ? sim->global_time() : 0;
}

uint64_t ComputeUnitCore::shader_cycles() const {
  if (!issue_clock_ || !engine() || !engine()->is_created()) {
    return cycle_count();
  }
  // The restored duration contributes a fixed number of cycles. Rounding
  // the sum of the two tick counts can map adjacent edges to one cycle.
  const uint64_t origin = issue_clock_->latency_cycles(model_realtime_origin_);
  const uint64_t edge = issue_clock_->cycle_at_or_after(current_tick());
  return edge > simdojo::kMaxCycle - origin ? simdojo::kMaxCycle : origin + edge;
}

uint64_t ComputeUnitCore::model_realtime_timestamp() const {
  const auto *sim = engine();
  if (issue_clock_ && sim && sim->is_created()) {
    return simdojo::add_ticks(model_realtime_origin_, current_tick());
  }
  return model_realtime_origin_ + (sim ? sim->global_time() : 0);
}

simdojo::Tick ComputeUnitCore::current_partition_tick() const {
  return engine()->context(partition_id()).current_tick();
}

void ComputeUnitCore::schedule_resume_event(simdojo::Event &event) {
  if (engine()) {
    engine()->schedule_event_now(&event);
  }
}

std::optional<uint32_t> ComputeUnitCore::xcc_id() const { return physical_xcc_id_; }

bool InstructionComputeUnitView::update_trap_address(bool memory, uint64_t mask, uint64_t value) {
  const auto &update = raw_cu().trap_address_updater_;
  return update && update(raw_wavefront(), memory, mask, value);
}

bool InstructionComputeUnitView::in_multiwave_workgroup() const {
  const auto &wave = raw_wavefront();
  return raw_cu().barrier_wgs_.contains(wg_key(wave.dispatch_id(), wave.wg_id()));
}

void InstructionComputeUnitView::update_shader_perf_level(uint32_t id, int change) {
  if (raw_wavefront().uses_separate_trap_ctrl() ||
      (raw_wavefront().status_raw() & Wavefront::kStatusPerfEnableMask)) {
    raw_cu().shader_perf_levels_[id & 15u] += change;
  }
}

void InstructionComputeUnitView::emit_shader_trace_data(uint32_t data) {
  const auto &notify = raw_cu().shader_trace_handler_;
  const bool has_enable =
      arch() == rocjitsu::IsaFamily::Rdna1 || arch() == rocjitsu::IsaFamily::Rdna2 ||
      arch() == rocjitsu::IsaFamily::Cdna1 || arch() == rocjitsu::IsaFamily::Cdna2 ||
      arch() == rocjitsu::IsaFamily::Cdna3 || arch() == rocjitsu::IsaFamily::Cdna4;
  if (notify &&
      (!has_enable || (raw_wavefront().status_raw() & Wavefront::kStatusTraceEnableMask))) {
    notify(raw_wavefront(), data);
  }
}

bool ComputeUnitCore::can_issue_clause_member(Wavefront &wave, const Instruction &inst,
                                              uint32_t encoding) {
  enum : uint8_t { none, valu, smem, lds, flat, vmem };
  uint8_t kind = none;
  switch (inst.amdgpu_execution_block()) {
  case ExecutionBlock::VALU:
    kind = valu;
    break;
  case ExecutionBlock::SMEM:
    kind = smem;
    break;
  case ExecutionBlock::LDS:
    if (!(encoding & (1u << 17)) && !inst.mnemonic().starts_with("ds_gws")) {
      kind = lds;
    }
    break;
  case ExecutionBlock::VMEM:
    kind = inst.mnemonic().starts_with("flat_") ? flat : vmem;
    break;
  default:
    break;
  }

  // Internal NOPs consume a position, including in BREAK_SPAN. A leading
  // NOP has no issue class yet, so it cannot reserve a pipe.
  const bool clause_nop = wave.clause_remaining_ && inst.mnemonic() == "s_nop";
  if (clause_nop) {
    kind = wave.clause_kind_;
  }
  // Messages, GDS and transfers of control end a homogeneous clause.
  if ((!kind && !clause_nop) || (wave.clause_kind_ && wave.clause_kind_ != kind)) {
    wave.clause_remaining_ = 0;
    wave.clause_kind_ = none;
  }
  if (!kind && !clause_nop) {
    return true;
  }
  Wavefront *&owner = clause_owners_[kind];
  if (owner && owner != &wave && owner->clause_remaining_ && owner->clause_kind_ == kind &&
      owner->state() == WfState::RUNNING && !owner->debug_paused()) {
    return false;
  }
  owner = nullptr;
  if (wave.clause_remaining_) {
    wave.clause_kind_ = kind;
    --wave.clause_remaining_;
    ++wave.clause_run_;
    if (wave.clause_interval_ && wave.clause_run_ == wave.clause_interval_) {
      wave.clause_run_ = 0;
    } else if (kind && wave.clause_remaining_) {
      owner = &wave;
    }
  }
  return true;
}

bool InstructionComputeUnitView::signal_queue_exception(
    uint32_t queue_id, uint32_t process_id, uint64_t status, bool clear_debug_stop_on_success,
    bool retain_failure_for_debugger, QueueExceptionDeliveryPolicy delivery_policy,
    bool retain_wave) {
  return raw_cu().defer_queue_exception(retain_wave ? &raw_wavefront() : nullptr, queue_id,
                                        process_id, status, clear_debug_stop_on_success,
                                        retain_failure_for_debugger, delivery_policy);
}

uint32_t InstructionComputeUnitView::fetch_instruction_word(uint64_t address,
                                                            uint32_t process_id) const {
  if (process_id == 0) {
    return raw_cu().memory()->fetch32(address);
  }
  if (!raw_cu().gpu_vm()) {
    return 0;
  }
  const auto access = raw_cu().gpu_vm()->snapshot_vmid(process_id);
  uint32_t word = 0;
  const auto bytes = std::span<std::byte>(reinterpret_cast<std::byte *>(&word), sizeof(word));
  return access && access->read(address, bytes, VmAccessKind::Execute) == VmAccessOutcome::Complete
             ? word
             : 0;
}

// The logical register access has already been observed. Accessing the
// shared physical storage here must not synthesize a second notification.
uint64_t Wavefront::read_backed_sgpr_pair(const SgprPair &pair) const {
  const uint32_t lo = cu_.read_sgpr_storage(pair.physical_base);
  const uint64_t hi =
      pair.backed_words == 2 ? cu_.read_sgpr_storage(pair.physical_base + 1) : pair.local >> 32;
  return (hi << 32) | lo;
}

void Wavefront::write_backed_sgpr_pair(SgprPair &pair, uint64_t value) {
  cu_.sgpr_file_[pair.physical_base] = static_cast<uint32_t>(value);
  if (pair.backed_words == 2) {
    cu_.sgpr_file_[pair.physical_base + 1] = static_cast<uint32_t>(value >> 32);
  } else {
    pair.local = value;
  }
}

uint32_t Wavefront::debug_sgpr_capacity() const {
  return sgpr_alloc_.count ? cu_.sgpr_allocation_block_size() : 0;
}

uint32_t Wavefront::debug_read_sgpr(uint32_t reg) const {
  if (reg > UINT32_MAX - sgpr_alloc_.base) {
    return 0;
  }
  return cu_.read_sgpr_storage(sgpr_alloc_.base + reg);
}

uint32_t Wavefront::debug_read_vgpr(uint32_t reg, uint32_t lane) const {
  return cu_.read_vgpr_storage_bounded(vgpr_alloc_.base + reg, lane);
}

void Wavefront::debug_write_sgpr(uint32_t reg, uint32_t value) {
  if (reg <= UINT32_MAX - sgpr_alloc_.base) {
    cu_.write_sgpr(sgpr_alloc_.base + reg, value);
  }
}

void Wavefront::debug_write_vgpr(uint32_t reg, uint32_t lane, uint32_t value) {
  cu_.write_vgpr(vgpr_alloc_.base + reg, lane, value);
}

void ComputeUnitCore::observe_scalar_register_read(const Wavefront &wf, RegisterRef reg) const {
  plugin_group_->onAmdgpuReadScalarRegister(&wf, reg);
}

void ComputeUnitCore::observe_scalar_register_write(const Wavefront &wf, RegisterRef reg) const {
  plugin_group_->onAmdgpuWriteScalarRegister(&wf, reg);
}

void ComputeUnitCore::observe_vgpr_read(const Wavefront *wf, uint32_t reg_idx, uint64_t lane_mask,
                                        uint8_t byte_mask) const {
  plugin_group_->onAmdgpuReadVgprLanes(wf, reg_idx, lane_mask, byte_mask);
}

void ComputeUnitCore::observe_vgpr_write(const Wavefront *wf, uint32_t reg_idx, uint64_t lane_mask,
                                         uint8_t byte_mask) const {
  plugin_group_->onAmdgpuWriteVgprLanes(wf, reg_idx, lane_mask, byte_mask);
}

namespace {
constexpr uint32_t kPrivilegedStatusBit = 1u << 5;

bool has_setreg_vgpr_msb_fixup(const ComputeUnitCore::Config &config) {
  const IsaTargetRegistry &registry = default_isa_target_registry();
  const IsaTargetBinding *target = nullptr;
  if (config.target != ROCJITSU_CODE_TARGET_INVALID) {
    target = registry.find_target(config.target);
  } else if (const IsaTargetDescriptor *descriptor = registry.find(config.arch)) {
    target = registry.find_default_target(*descriptor);
  }
  return target != nullptr && target->capabilities.setreg_vgpr_msb_fixup;
}

bool is_privileged(const Wavefront &wf) { return (wf.status_raw() & kPrivilegedStatusBit) != 0; }

std::string_view instruction_execution_error_name(InstructionExecutionError error) {
  switch (error) {
  case InstructionExecutionError::None:
    return "none";
  case InstructionExecutionError::InvalidInstructionEncoding:
    return "invalid instruction encoding";
  case InstructionExecutionError::UnsupportedOperandValue:
    return "unsupported operand value";
  case InstructionExecutionError::MissingExecutionBackend:
    return "operand execution backend is not linked";
  case InstructionExecutionError::InvalidRegisterAccess:
    return "invalid register access";
  case InstructionExecutionError::UnimplementedInstruction:
    return "unimplemented instruction";

  case InstructionExecutionError::DecodeFailure:
    return "instruction decode failure";
  case InstructionExecutionError::IllegalInstruction:
    return "illegal instruction";
  case InstructionExecutionError::PluginFailure:
    return "plugin failure";
  case InstructionExecutionError::GwsFailure:
    return "GWS failure";
  }
  return "unknown instruction execution error";
}

uint32_t pack_barrier_state(uint32_t member_count, uint32_t signal_count,
                            uint32_t allocation_blocks = 0) {
  return 1u | ((member_count & 0x7fu) << 4) | ((signal_count & 0x7fu) << 16) |
         ((allocation_blocks & 0x7u) << 24);
}
} // namespace

template <GpuIsa Isa>
util::Result validate_compute_unit_config(const ComputeUnitCore::Config &config,
                                          util::DiagnosticEmitter emit_error) {
  using Limits = IsaExecComputeUnit<simdojo::ExecMode::FUNCTIONAL, Isa>;

  if (config.num_wf_slots > Isa::MAX_WF_SLOTS) {
    return emit_error.emit() << "num_wf_slots exceeds the ISA maximum of " << Isa::MAX_WF_SLOTS;
  }

  const uint32_t vgprs_per_block = Limits::effective_vgpr_allocation_block_size(config);
  if (vgprs_per_block > Limits::MAX_VGPRS_PER_BLOCK) {
    return emit_error.emit() << "effective VGPRs per wavefront exceeds the ISA maximum of "
                             << Limits::MAX_VGPRS_PER_BLOCK;
  }

  const uint64_t vgpr_file_registers = static_cast<uint64_t>(config.num_wf_slots) * vgprs_per_block;
  if (vgpr_file_registers > std::numeric_limits<uint32_t>::max() ||
      vgpr_file_registers > Limits::MAX_VGPR_FILE_REGISTERS) {
    return emit_error.emit() << "configured VGPR file exceeds the ISA maximum capacity";
  }
  return util::Result::success();
}

std::unique_ptr<Decoder> ComputeUnitCore::create_decoder(const Config &config) {
  return config.target == ROCJITSU_CODE_TARGET_INVALID
             ? Decoder::create(config.arch)
             : Decoder::create(default_isa_target_registry(), config.target);
}

util::FailureOr<std::string>
ComputeUnitCore::disassemble_instruction(std::span<const uint32_t> encoding, uint64_t pc,
                                         util::DiagnosticEmitter diagnostic) const {
  Instruction::ScopedHeapAllocation heap_allocation;
  util::StringDiagnostic error;
  auto decoded = decoder_->decode_window(encoding, pc, error.emitter());
  if (decoded.failed()) {
    diagnostic.emit() << std::format("cannot disassemble captured instruction at PC {:#x}: {}", pc,
                                     error.message());
    return util::Result::failure();
  }
  return decoded.value()->disassemble();
}

bool InstructionComputeUnitView::deliver_sendmsg(Wavefront &wf, uint32_t message) {
  if (raw_cu().handle_sendmsg(wf, message)) {
    return true;
  }
  if (arch() != rocjitsu::IsaFamily::Rdna1 && arch() != rocjitsu::IsaFamily::Rdna2) {
    return true;
  }
  // GFX10 SENDMSG IDs from the SOPP message table. An installed handler may
  // implement these operations for either a graphics queue or a compute trap.
  enum class Gfx10Message {
    Gs = 2,
    GsDone = 3,
    SaveWave = 4,
    StallWaveGen = 5,
    HaltWaves = 6,
    OrderedPsDone = 7,
    GsAllocReq = 9
  };
  switch (static_cast<Gfx10Message>(message & 0xfu)) {
  case Gfx10Message::Gs:
  case Gfx10Message::GsDone:
  case Gfx10Message::OrderedPsDone:
  case Gfx10Message::GsAllocReq:
    wf.report_instruction_execution_error(InstructionExecutionError::MissingExecutionBackend,
                                          "graphics message requires a graphics backend");
    return false;
  case Gfx10Message::SaveWave:
  case Gfx10Message::StallWaveGen:
  case Gfx10Message::HaltWaves:
    wf.report_instruction_execution_error(InstructionExecutionError::MissingExecutionBackend,
                                          "wave-control message requires a compute backend");
    return false;
  default:
    return true;
  }
}

util::FailureOr<uint64_t> InstructionComputeUnitView::return_message(uint32_t message) {
  const auto &cu = raw_cu();
  auto &wf = raw_wavefront();
  switch (message) {
  case 0x80: // GET_DOORBELL
    return cu.doorbell_resolver_ ? cu.doorbell_resolver_(wf).value_or(0xbad) : 0xbad;
  case 0x81: // GET_DDID
    return wf.dispatch_id();
  case 0x82: // GET_TMA
  case 0x85: // GET_TBA
    return trap_message_address(message);
  case 0x83: // GET_REALTIME
    return wf.realtime_timestamp();
  case 0x87: { // RTN_GET_SE_HW_ID (CDNA5 ISA section 5.4, Table 19)
    if (cu.arch() != IsaFamily::Cdna5) {
      return 0;
    }
    // Each modeled device numbers its XCDs from zero. That rank is the
    // Virtual_XCC_ID even when a queue mask excludes some CUs.
    const auto xcc = cu.xcc_id();
    const uint32_t se = cu.shader_engine_id();
    if (!xcc || *xcc > 0xf || se > 0xf) {
      wf.report_instruction_execution_error(InstructionExecutionError::UnsupportedOperandValue,
                                            "GET_SE_HW_ID requires four-bit XCC and SE IDs");
      return util::Result::failure();
    }
    return (*xcc << 16) | se;
  }
  case 0x84: // SAVE_WAVE
    if (wf.in_trap_handler()) {
      // SPI must reserve a distinct GPU save record before the handler can store
      // its registers. The model has no per-wave context-save allocator.
      wf.report_instruction_execution_error(InstructionExecutionError::MissingExecutionBackend,
                                            "privileged SAVE_WAVE requires a CWSR record");
      return util::Result::failure();
    }
    [[fallthrough]]; // An ordinary shader's SAVE_WAVE becomes MSG_ILLEGAL_RTN.
  case 0xff:         // MSG_ILLEGAL_RTN
    return 0;
  default:
    return 0;
  }
}

ComputeUnitCore::ComputeUnitCore(std::string name, const Config &config, GpuMemory *memory,
                                 L2Cache *l2, uint32_t wf_size, uint32_t vgpr_storage_lane_count,
                                 uint32_t vgpr_allocation_block_size)
    : simdojo::CompositeComponent(std::move(name)), config_(config),
      arithmetic_(config.arithmetic,
                  config.host_cpu_flags ? *config.host_cpu_flags : resolve_host_cpu_flags()),
      memory_(memory), wf_size_(wf_size), vgpr_storage_lane_count_(vgpr_storage_lane_count),
      vgpr_allocation_block_size_(vgpr_allocation_block_size),
      scratch_slots_per_cu_(config.num_wf_slots), scratch_ids_per_cu_(config.num_wf_slots),
      setreg_vgpr_msb_fixup_(has_setreg_vgpr_msb_fixup(config)), decoder_(create_decoder(config)),
      l2_(l2), l1_scalar_(l2),
      l1_vector_(l2, memory ? memory->transaction_policy() : MemoryTransactionPolicy{},
                 host_cpu_flags()),
      inst_cache_(l2), lds_(config.lds_size_kb), scalar_mem_pipeline_(&l1_scalar_),
      global_mem_pipeline_(&l1_vector_, l2), local_mem_pipeline_() {
  // Admitted built-in architectures always provide a decoder.
  assert(decoder_ && "validated ComputeUnit architecture must provide a decoder");

  direct_gfx11_gfx12_encodings_ =
      config.arch == IsaFamily::Rdna3 || config.arch == IsaFamily::Rdna3_5 ||
      config.arch == IsaFamily::Rdna4 || config.arch == IsaFamily::Cdna5;

  // Decoded instructions use heap storage: cache entries and asynchronous
  // work can outlive an issue quantum and move between execution workers.
  // Do not install this decoder's pool on the constructing thread.

  wfs_.resize(config.num_wf_slots);
  shader_engine_scratch_ids_.assign(config.num_wf_slots, kNoShaderEngineScratchId);
  sgpr_file_.init(config.num_wf_slots * config.sgprs_per_wf, config.sgprs_per_wf);
  sgpr_block_owners_.resize(config.num_wf_slots);
  if (std::has_single_bit(config.sgprs_per_wf)) {
    sgpr_block_shift_ = std::countr_zero(config.sgprs_per_wf);
  }

  // Completer port: CP sends dispatch activation messages here.
  cpl_ = add_port(std::make_unique<simdojo::Port>("cpl", 0, this, simdojo::PortDirection::IN,
                                                  simdojo::PortProtocol::DISPATCH));
  cpl_->set_handler([this](simdojo::Tick, simdojo::Message *) { schedule_work(); });

  // Requester port: structural connection to shared L2 cache.
  req_ = add_port(std::make_unique<simdojo::Port>("req", 1, this, simdojo::PortDirection::OUT,
                                                  simdojo::PortProtocol::MEMORY));

  MemoryPipeline::FaultHandler vm_fault_handler =
      [this](Wavefront &wavefront, VmAccessOutcome outcome, uint64_t issue_pc) {
        handle_memory_access_failure(wavefront, outcome, issue_pc);
      };
  scalar_mem_pipeline_.set_fault_handler(vm_fault_handler);
  global_mem_pipeline_.set_fault_handler(vm_fault_handler);
  tensor_dma_pipeline_.set_fault_handler(std::move(vm_fault_handler));
}

ComputeUnitCore::~ComputeUnitCore() {
  for (const auto &wave : wfs_) {
    if (wave && wave->state() == WfState::GWS_WAIT) {
      gws_device_->notify_parked_wave_gone(*wave);
    }
  }
}

void ComputeUnitCore::report_unresolved_apertures(uint32_t identity, ProcessIdentityKind kind) {
  if (!guest_apertures_programmed_.load(std::memory_order_acquire) ||
      unresolved_aperture_reported_.exchange(true, std::memory_order_relaxed)) {
    return;
  }
  util::Logger::warn(
      std::format("{}: no unambiguous guest shader aperture for {} {} (retaining CU defaults)",
                  full_path(), kind == ProcessIdentityKind::Vmid ? "VMID" : "PASID", identity));
}

template <GpuIsa Isa>
static std::unique_ptr<ComputeUnitCore> create_functional_cu(std::string name,
                                                             const ComputeUnitCore::Config &config,
                                                             GpuMemory *memory, L2Cache *l2) {
  using Base = IsaExecComputeUnit<simdojo::ExecMode::FUNCTIONAL, Isa>;
  if constexpr (HasAsyncMma<Isa>) {
    // Select the quantum implementation once at construction. Configurations without
    // helpers need no runtime async check even on an eligible ISA.
    struct Asynchronous final : Base {
      using Base::Base;
      MmaAdmissionCache admission;
      FunctionalQuantumResult run_quantum() override {
        return this->run_quantum_with([this] { return Asynchronous::step(); });
      }
      bool step() override {
        return this->template step_impl<true>(&admission, Isa::ASYNC_MMA_WAVE_SIZE,
                                              HasAccVgpr<Isa>);
      }
    };
    if (config.async_resources && config.async_resources->helpers() &&
        async_mma_policy::supported(config.arch)) {
      return std::make_unique<Asynchronous>(std::move(name), config, memory, l2);
    }
  }
  struct Synchronous final : Base {
    using Base::Base;
    FunctionalQuantumResult run_quantum() override {
      return this->template run_quantum_with<true>([this] { return ComputeUnitCore::step(); });
    }
  };
  return std::make_unique<Synchronous>(std::move(name), config, memory, l2);
}

util::Result ComputeUnitCore::validate(const Config &config, util::DiagnosticEmitter emit_error) {
  const IsaTargetRegistry &registry = default_isa_target_registry();
  if (config.target != ROCJITSU_CODE_TARGET_INVALID) {
    const IsaTargetDescriptor *target_descriptor = registry.find(config.target);
    const IsaTargetBinding *target_binding = registry.find_target(config.target);
    if (target_descriptor == nullptr || target_binding == nullptr) {
      return emit_error.emit() << "unsupported concrete GPU target";
    }
    if (target_descriptor->family != config.arch) {
      return emit_error.emit()
             << "concrete GPU target does not belong to the configured architecture";
    }
    if (!target_descriptor->supports_execution ||
        !target_binding->capabilities.execution_implemented) {
      return emit_error.emit() << "execution is not implemented for the concrete GPU target";
    }
  }

  return with_compute_unit_isa(
      config.arch,
      [&]<GpuIsa Isa>() -> util::Result {
        // An image links only the ISA targets it was built with; a compute unit
        // of any other architecture would have no decoder. Checking this after
        // the architecture-to-ISA mapping keeps an architecture that has no
        // compute unit at all diagnosed as unsupported.
        const IsaTargetDescriptor *descriptor = registry.find(config.arch);
        if (descriptor == nullptr) {
          return emit_error.emit() << "architecture is not linked into this image";
        }
        // Without a concrete target the CU decodes with the architecture's
        // decoder, or with its default target's decoder when the architecture
        // has variants. A provider linked only for decoding executes neither.
        if (config.target == ROCJITSU_CODE_TARGET_INVALID) {
          bool executes = descriptor->supports_execution;
          if (executes && descriptor->variant_decoder_factory != nullptr) {
            const IsaTargetBinding *default_target = registry.find_default_target(*descriptor);
            executes =
                default_target != nullptr && default_target->capabilities.execution_implemented;
          }
          if (!executes) {
            return emit_error.emit() << "execution is not implemented for the architecture";
          }
        }
        return validate_compute_unit_config<Isa>(config, emit_error);
      },
      emit_error);
}

std::unique_ptr<ComputeUnitCore> ComputeUnitCore::create(std::string name, const Config &config,
                                                         GpuMemory *memory, L2Cache *l2,
                                                         simdojo::ExecMode exec_mode,
                                                         util::DiagnosticEmitter emit_error) {
  if (validate(config, emit_error).failed()) {
    return nullptr;
  }
  std::unique_ptr<ComputeUnitCore> compute_unit;
  const util::Result result = with_compute_unit_isa(
      config.arch,
      [&]<GpuIsa Isa>() -> util::Result {
        switch (exec_mode) {
        case simdojo::ExecMode::FUNCTIONAL:
          compute_unit = create_functional_cu<Isa>(std::move(name), config, memory, l2);
          return util::Result::success();
        case simdojo::ExecMode::CLOCKED:
          compute_unit = std::make_unique<IsaExecComputeUnit<simdojo::ExecMode::CLOCKED, Isa>>(
              std::move(name), config, memory, l2);
          return util::Result::success();
        }
        return emit_error.emit() << "Unsupported execution mode for ComputeUnit";
      },
      emit_error);
  if (result.failed()) {
    return nullptr;
  }
  return compute_unit;
}

bool ComputeUnitCore::takes_shader_engine_scratch_ids() const {
  if (!shader_engine_scratch_ || !shares_shader_engine_scratch_ids()) {
    return false;
  }
  // Mixed fixed/shared allocation could assign the same ID to two live waves.
  bool attached = false;
  for (const auto *peer : shader_engine_scratch_->compute_units()) {
    if (peer->shader_engine_id_ != shader_engine_id_) {
      continue;
    }
    if (peer->shader_engine_scratch_ != shader_engine_scratch_ ||
        !peer->shares_shader_engine_scratch_ids()) {
      return false;
    }
    attached |= peer == this;
  }
  return attached;
}

std::optional<uint32_t> ComputeUnitCore::shader_engine_scratch_id(uint32_t slot) const {
  std::lock_guard<std::recursive_mutex> wave_state_lock(wave_state_mutex_);
  if (slot >= wfs_.size() || !wfs_[slot] || wfs_[slot]->is_halted() ||
      shader_engine_scratch_ids_[slot] == kNoShaderEngineScratchId) {
    return std::nullopt;
  }
  return shader_engine_scratch_ids_[slot];
}

uint32_t ComputeUnitCore::free_scratch_ids(uint32_t limit, std::vector<uint32_t> *held) const {
  const uint32_t bound = std::min(limit, shader_engine_scratch_->waves_per_se());
  uint32_t free = bound;
  // Admissions are serialized. Concurrent retirement only frees IDs, so we
  // can snapshot claims without ever holding two CU locks together.
  for (const auto *peer : shader_engine_scratch_->compute_units()) {
    if (peer->shader_engine_id_ != shader_engine_id_) {
      continue;
    }
    std::lock_guard lock(peer->wave_state_mutex_);
    for (uint32_t slot = 0; slot < peer->active_slot_limit_; ++slot) {
      const uint32_t id = peer->shader_engine_scratch_ids_[slot];
      if (id < bound && peer->wfs_[slot] && !peer->wfs_[slot]->is_halted()) {
        assert(free > 0);
        --free;
        if (held) {
          held->push_back(id);
        }
      }
    }
  }
  return free;
}

uint32_t ComputeUnitCore::eligible_slot_limit(uint32_t scratch_limit, bool shared_ids) const {
  const uint32_t limit = scratch_limit == UINT32_MAX ? config_.num_wf_slots : scratch_slots_per_cu_;
  if (shared_ids) {
    return limit;
  }
  return scratch_limit <= scratch_scoreboard_base_
             ? 0
             : std::min(limit, scratch_limit - scratch_scoreboard_base_);
}

template <typename Reserve>
size_t ComputeUnitCore::place_waves(uint32_t resident_limit, uint32_t slot_limit,
                                    uint32_t simd_capacity, uint32_t vgprs_per_wf, size_t count,
                                    Reserve reserve) const {
  // Check and reservation use the same ascending slot order. Count residents
  // outside the scratch-eligible prefix too, as they can occupy the same SIMD.
  std::array<uint64_t, kMaxVgprFileSimds> used;
  if (simd_capacity) {
    used.fill(0);
    for (uint32_t slot = 0; slot < resident_limit; ++slot) {
      if (wfs_[slot] && !wfs_[slot]->is_halted()) {
        const uint32_t simd = admission_file(slot);
        if (simd >= used.size()) {
          return 0;
        }
        used[simd] += wfs_[slot]->num_vgprs();
      }
    }
  }

  // Skip the dense occupied prefix. With holes, scan it once for the entire batch.
  const auto active =
      resident_limit ? static_cast<uint32_t>(wave_activity_.load(std::memory_order_relaxed)) : 0;
  uint32_t slot = active == resident_limit ? active : 0;
  size_t placed = 0;
  for (; slot < slot_limit && placed < count; ++slot) {
    if (slot < resident_limit && wfs_[slot] && !wfs_[slot]->is_halted()) {
      continue;
    }
    if (simd_capacity) {
      const uint32_t simd = admission_file(slot);
      if (simd >= used.size()) {
        break;
      }
      if (used[simd] + vgprs_per_wf > simd_capacity) {
        continue;
      }
      used[simd] += vgprs_per_wf;
    }
    if (!reserve(slot, placed)) {
      break;
    }
    ++placed;
  }
  return placed;
}

Wavefront *ComputeUnitCore::dispatch_wf(uint32_t wg_id, uint64_t pc, uint32_t num_sgprs,
                                        uint32_t num_vgprs, uint32_t wave_size,
                                        uint32_t scratch_wave_limit_per_se) {
  Wavefront *wave = nullptr;
  (void)dispatch_wfs({&wave, 1}, wg_id, pc, num_sgprs, num_vgprs, wave_size,
                     scratch_wave_limit_per_se);
  return wave;
}

size_t ComputeUnitCore::dispatch_wfs(std::span<Wavefront *> waves, uint32_t wg_id, uint64_t pc,
                                     uint32_t num_sgprs, uint32_t num_vgprs, uint32_t wave_size,
                                     uint32_t scratch_wave_limit_per_se, Launch launch) {
  const bool shared_ids = uses_shader_engine_scratch_ids(scratch_wave_limit_per_se);
  const uint32_t slot_limit = eligible_slot_limit(scratch_wave_limit_per_se, shared_ids);
  auto reserve = [&](auto next_id) {
    std::lock_guard lock(wave_state_mutex_);
    return place_waves(active_slot_limit_, slot_limit, admission_capacity(), num_vgprs,
                       waves.size(), [&](uint32_t slot, size_t index) {
                         auto *wf =
                             dispatch_wf_at_locked(slot, wg_id, pc, num_sgprs, num_vgprs, wave_size,
                                                   std::nullopt, launch, next_id());
                         if (!wf) {
                           return false;
                         }
                         waves[index] = wf;
                         return true;
                       });
  };
  if (!shared_ids) {
    return reserve([] { return kNoShaderEngineScratchId; });
  }

  // Snapshot peer reservations before locking this CU. Assign the lowest
  // available IDs in order, with one scan of the peers per workgroup.
  std::vector<uint32_t> held;
  const uint32_t free = free_scratch_ids(scratch_wave_limit_per_se, &held);
  waves = waves.first(std::min<size_t>(waves.size(), free));
  std::ranges::sort(held);
  auto next_held = held.begin();
  uint32_t next = 0;
  return reserve([&] {
    while (next_held != held.end() && *next_held == next) {
      ++next_held;
      ++next;
    }
    return next++;
  });
}

Wavefront *ComputeUnitCore::dispatch_wf_at(uint32_t wf_id, uint32_t wg_id, uint64_t pc,
                                           uint32_t num_sgprs, uint32_t num_vgprs,
                                           uint32_t wave_size) {
  return dispatch_wf_at(wf_id, wg_id, pc, num_sgprs, num_vgprs, wave_size, std::nullopt);
}

Wavefront *ComputeUnitCore::dispatch_wf_at(uint32_t wf_id, uint32_t wg_id, uint64_t pc,
                                           uint32_t num_sgprs, uint32_t num_vgprs,
                                           uint32_t wave_size,
                                           std::optional<uint32_t> register_block,
                                           std::optional<uint32_t> shader_engine_scratch_id) {
  // Check restored IDs against the same peer snapshot as ordinary admission.
  // Obtain it before taking this CU's wave-state lock.
  if (shader_engine_scratch_id) {
    if (!takes_shader_engine_scratch_ids() ||
        *shader_engine_scratch_id >= shader_engine_scratch_->waves_per_se()) {
      return nullptr;
    }
    std::vector<uint32_t> held;
    free_scratch_ids(UINT32_MAX, &held);
    if (std::ranges::find(held, *shader_engine_scratch_id) != held.end()) {
      return nullptr;
    }
  }
  std::lock_guard<std::recursive_mutex> wave_state_lock(wave_state_mutex_);
  return dispatch_wf_at_locked(wf_id, wg_id, pc, num_sgprs, num_vgprs, wave_size, register_block,
                               Launch::Immediate,
                               shader_engine_scratch_id.value_or(kNoShaderEngineScratchId));
}

Wavefront *ComputeUnitCore::dispatch_wf_at_locked(uint32_t wf_id, uint32_t wg_id, uint64_t pc,
                                                  uint32_t num_sgprs, uint32_t num_vgprs,
                                                  uint32_t wave_size,
                                                  std::optional<uint32_t> register_block,
                                                  Launch launch, uint32_t shared_scratch_id) {
  assert(wfs_.size() == config_.num_wf_slots && "wavefront slots not properly initialized");
  if (!fits_registers(num_sgprs, num_vgprs) || wf_id >= config_.num_wf_slots ||
      (wfs_[wf_id] && !wfs_[wf_id]->is_halted())) {
    return nullptr;
  }

  if (!wfs_[wf_id]) {
    wfs_[wf_id] = create_wavefront(wf_id);
  }
  auto *wf = wfs_[wf_id].get();
  wf->activity_tracked_ = true;
  const uint32_t dispatched_wave_size = wave_size == 0 ? wf->default_wf_size_ : wave_size;
  if ((dispatched_wave_size != 32 && dispatched_wave_size != 64) ||
      dispatched_wave_size > wf->max_wf_size_) {
    return nullptr;
  }

  int32_t sgpr_base = sgpr_file_.allocate(num_sgprs, register_block);
  if (sgpr_base < 0) {
    return nullptr;
  }

  int32_t vgpr_base =
      register_block ? allocate_vgprs_at(num_vgprs, *register_block) : allocate_vgprs(num_vgprs);
  if (vgpr_base < 0) {
    sgpr_file_.free(static_cast<uint32_t>(sgpr_base));
    return nullptr;
  }

  // Invalidate the L1 scalar cache so this wavefront reads fresh kernel
  // arguments from L2/memory rather than stale lines from a prior kernel.
  // On real hardware, the driver issues s_dcache_inv at kernel launch.
  l1_scalar_.invalidate_all();

  wf->wf_size_ = dispatched_wave_size;
  wf->wg_id_ = wg_id;
  wf->pc = pc;
  last_entry_pc_.store(pc, std::memory_order_relaxed);
  last_vmid_.store(wf->process_id(), std::memory_order_relaxed);
  wf->sgpr_alloc_ = {static_cast<uint32_t>(sgpr_base), num_sgprs};
  wf->vgpr_alloc_ = {static_cast<uint32_t>(vgpr_base), num_vgprs};
  const uint32_t backed_sgprs = arch_is_cdna_4_or_lower(arch())
                                    ? Wavefront::rounded_sgpr_count(num_sgprs, config_.sgprs_per_wf)
                                    : (num_sgprs ? config_.sgprs_per_wf : 0);
  wf->direct_sgpr_count_ = std::min(backed_sgprs, kFlatScratchSelectorFirst);
  wf->num_vgprs_ = num_vgprs;
  wf->set_accum_vgpr_base(0);
  wf->exec_ = wf->lane_mask();
  wf->vgpr_write_mask_ = wf->lane_mask();
  wf->vcc_ = {};
  wf->scratch_base_ = {};
  if (arch() == rocjitsu::IsaFamily::Cdna3) {
    const uint32_t end = cdna3::sgpr_alias_end(num_sgprs);
    auto bind_pair = [&](Wavefront::SgprPair &pair, uint32_t first) {
      if (first < config_.sgprs_per_wf) {
        pair.physical_base = wf->sgpr_alloc_.base + first;
        pair.backed_words = std::min(2u, config_.sgprs_per_wf - first);
      }
    };
    bind_pair(wf->vcc_, cdna3::vcc_base(end));
    bind_pair(wf->scratch_base_, cdna3::flat_scratch_base(end));
    wf->memory_wait_shadow_.set_sgpr_alias_end(end);
  }
  wf->m0_ = 0;
  wf->set_shader_engine_id(shader_engine_id_);
  shader_engine_scratch_ids_[wf_id] = shared_scratch_id;
  wf->set_scratch_scoreboard_id(shared_scratch_id == kNoShaderEngineScratchId
                                    ? scratch_scoreboard_base_ + wf_id
                                    : shared_scratch_id);
  // Standalone dispatch supplies export storage and pre-populated GFX11 pixel
  // parameters. A graphics frontend may withhold either grant after dispatch.
  const bool gfx11 = arch() == rocjitsu::IsaFamily::Rdna3 || arch() == rocjitsu::IsaFamily::Rdna3_5;
  wf->set_status_raw((has_typed_export_waits(arch()) ? Wavefront::kStatusExportReadyMask : 0u) |
                     (gfx11 ? Wavefront::kStatusParamReadyMask : 0u));
  wf->flat_pointer32_ = flat_pointer32_;
  wf->set_apertures(shared_aperture_base_, shared_aperture_limit_, private_aperture_base_,
                    private_aperture_limit_, /*override_launch=*/false);
  ++wf->dispatch_generation_;
  if (wf->dispatch_generation_ == 0) {
    ++wf->dispatch_generation_;
  }
  wf->set_state(launch == Launch::Held || holds_placed_waves() ? WfState::PRE_LAUNCH
                                                               : WfState::RUNNING);
  wf->set_ready_cycle(cycle_counter_);
  wf->trace_inst_count_ = 0;

  sgpr_block_owners_[static_cast<uint32_t>(sgpr_base) / config_.sgprs_per_wf] = {
      wf, static_cast<uint32_t>(sgpr_base) + config_.sgprs_per_wf};
  set_vgpr_block_owner(static_cast<uint32_t>(vgpr_base), wf);

  util::Logger::cp([&](auto &os) {
    os << "DISPATCH_WF cu=" << full_path() << " wf=" << wf->wf_id() << " slot=" << wf_id << " pc=0x"
       << std::hex << pc << std::dec << " wg=" << wg_id << " pid=" << wf->process_id();
  });

  if (launch == Launch::Immediate) {
    if (wave_reservation_handler_)
      wave_reservation_handler_(*wf);
    schedule_work();
  }
  return wf;
}

util::Result ComputeUnitCore::bind_issue_driver(std::function<void()> wake,
                                                util::DiagnosticEmitter emit_error) {
  if (!wake || driver_ != Driver::Local || engine() || has_active_wfs() || wfs_.size() > 64)
    return emit_error.emit() << name() << ": issue driver requires an idle detached CU, "
                             << "at most 64 slots and a wakeup";
  driver_ = Driver::External;
  on_pool_ready_ = std::move(wake);
  return util::Result::success();
}

util::Result ComputeUnitCore::bind_issue_driver(const simdojo::ClockDomain &clock,
                                                std::function<void()> wake,
                                                util::DiagnosticEmitter emit_error) {
  const auto result = bind_issue_driver(std::move(wake), emit_error);
  if (result.succeeded()) {
    issue_clock_ = &clock;
  }
  return result;
}

void ComputeUnitCore::commit_workgroup(const PlacedWorkgroup &group, Launch launch) {
  if (launch == Launch::Held) {
    std::lock_guard<std::recursive_mutex> wave_state_lock(wave_state_mutex_);
    const bool held = holds_placed_waves();
    for (Wavefront *wave : group.waves) {
      assert(&wave->raw_cu() == this && wave->state() == WfState::PRE_LAUNCH);
      if (!held)
        wave->set_state(WfState::RUNNING);
      if (wave_reservation_handler_)
        wave_reservation_handler_(*wave);
    }
  }
  workgroup_placed(group);
  schedule_work();
}

bool ComputeUnitCore::launch_wave(Wavefront &wf, std::optional<uint64_t> generation) {
  {
    std::lock_guard<std::recursive_mutex> wave_state_lock(wave_state_mutex_);
    if (&wf.raw_cu() != this || wf.state() != WfState::PRE_LAUNCH ||
        (generation && wf.dispatch_generation() != *generation)) {
      return false;
    }
    wf.set_state(WfState::RUNNING);
    wf.set_ready_cycle(cycle_counter_);
  }
  // The pool wakeup takes the command processor's queue lock, which is
  // acquired before the wave-state lock elsewhere.
  schedule_work();
  return true;
}

size_t ComputeUnitCore::num_wfs() const {
  std::lock_guard<std::recursive_mutex> wave_state_lock(wave_state_mutex_);
  size_t count = 0;
  for (const auto &w : wfs_) {
    if (w && !w->is_halted()) {
      ++count;
    }
  }
  return count;
}

void ComputeUnitCore::free_wavefront_resources(Wavefront &wf) {
  std::lock_guard<std::recursive_mutex> wave_state_lock(wave_state_mutex_);
  scalar_mem_pipeline_.cancel(wf);
  global_mem_pipeline_.cancel(wf);
  local_mem_pipeline_.cancel(wf);
  tensor_dma_pipeline_.cancel(wf);
  if (wf.sgpr_alloc().count > 0) {
    sgpr_block_owners_[wf.sgpr_alloc().base / config_.sgprs_per_wf] = {};
    sgpr_file_.free(wf.sgpr_alloc().base);
    free_vgprs(wf.vgpr_alloc().base);
  }
  // A wave halted or aborted while parked at a GWS rendezvous never went through
  // the store's wake path, so reconcile the device-global parked bookkeeping here
  // while the wave is still in GWS_WAIT -- reset() below clears its park state and
  // process id (see GwsDevice).
  if (wf.state() == WfState::GWS_WAIT) {
    gws_device_->notify_parked_wave_gone(wf);
  }
  wf.trace_inst_count_ = 0;
  wf.reset();
}

namespace {

/// Move the notifications @p self is to deliver from @p pending to @p taken, in order.
template <typename Notice>
void take_owned_notices(std::vector<Notice> &pending, std::vector<Notice> &taken,
                        std::thread::id self) {
  auto kept = pending.begin();
  for (auto it = pending.begin(); it != pending.end(); ++it) {
    if (it->owner == self || it->owner == std::thread::id{}) {
      taken.push_back(std::move(*it));
    } else {
      if (kept != it) {
        *kept = std::move(*it);
      }
      ++kept;
    }
  }
  pending.erase(kept, pending.end());
}

} // namespace

void ComputeUnitCore::flush_execution_notifications() {
  const std::thread::id self = std::this_thread::get_id();
  // Loops because a notification can retire more work and queue another
  // notification behind it; draining to empty keeps that from waiting for whatever
  // takes the wave-state lock next.
  for (;;) {
    bool capacity_changed = false;
    std::vector<PendingExecutionFailure> execution_failures;
    std::vector<PendingDispatchFailure> failures;
    std::vector<PendingQueueException> exceptions;
    std::vector<PendingWorkgroupNotice> completions;
    std::vector<PendingWorkgroupNotice> withdrawn;
    {
      std::lock_guard<std::recursive_mutex> wave_state_lock(wave_state_mutex_);
      take_owned_notices(pending_dispatch_failures_, failures, self);
      take_owned_notices(pending_execution_failures_, execution_failures, self);
      take_owned_notices(pending_queue_exceptions_, exceptions, self);
      // A queue fault makes the CP abort the queue's other dispatches, which turns
      // their queued completions into withdrawals. Leave completions queued until
      // no fault is left to send, so none is reported for a cancelled dispatch.
      if (failures.empty() && execution_failures.empty() && exceptions.empty()) {
        take_owned_notices(pending_wg_withdrawals_, withdrawn, self);
        take_owned_notices(pending_wg_completions_, completions, self);
        capacity_changed = std::exchange(pending_capacity_change_, false);
        if (withdrawn.empty() && completions.empty() && !capacity_changed) {
          return;
        }
      }
    }
    // The lock is released here, so taking hw_queue_mutex_ below cannot invert
    // against the CP's dispatch path.
    if (queue_fault_sink_) {
      for (const auto &failure : execution_failures)
        queue_fault_sink_->execution_failure(failure.queue_id, failure.process_id, failure.reason);
      for (const auto &failure : failures)
        queue_fault_sink_->dispatch_failure(failure.queue_id, failure.process_id,
                                            failure.dispatch_id, failure.vm_outcome);
    }
    for (const auto &exception : exceptions) {
      const bool delivered =
          queue_exception_handler_
              ? queue_exception_handler_(exception.queue_id, exception.process_id, exception.status,
                                         exception.retain_failure_for_debugger,
                                         exception.delivery_policy)
              : queue_fault_sink_ && queue_fault_sink_->deliver_exception(
                                         exception.queue_id, exception.process_id, exception.status,
                                         exception.delivery_policy ==
                                             QueueExceptionDeliveryPolicy::WaitForAcknowledgment);
      if (!delivered && exception.delivery_policy == QueueExceptionDeliveryPolicy::PublishOrFail) {
        if (auto *sim_engine = engine()) {
          sim_engine->request_exit(
              std::format("Failed to deliver queue exception {:#x} for process {} queue {}",
                          exception.status, exception.process_id, exception.queue_id),
              /*code=*/1);
        }
      }
      if (delivered && exception.wave != nullptr) {
        std::lock_guard<std::recursive_mutex> wave_state_lock(wave_state_mutex_);
        // Queue teardown can reclaim this slot while the external handler is
        // waiting for acknowledgement. Only commit ownership to the wave that
        // originally queued the exception.
        if (exception.wave->process_id() == exception.process_id &&
            exception.wave->queue_id() == exception.queue_id) {
          exception.wave->add_trap_runtime_exception_status(exception.status);
          if (exception.clear_debug_stop_on_success) {
            exception.wave->set_debug_halted(false);
            exception.wave->set_status_halt(false);
          }
        }
      }
    }
    for (const auto &workgroup : withdrawn)
      workgroup_withdrawn(workgroup.workgroup.dispatch_id, workgroup.workgroup.workgroup_id);
    std::vector<RetiredWorkgroup> ready;
    ready.reserve(completions.size());
    for (const auto &completion : completions) {
      workgroup_completed(completion.workgroup.dispatch_id, completion.workgroup.workgroup_id);
      ready.push_back(completion.workgroup);
    }
    if (!ready.empty() && retire_)
      retire_(ready);
    if (capacity_changed && capacity_event_ && engine())
      engine()->schedule_event_now(capacity_event_);
  }
}

bool ComputeUnitCore::enter_trap_handler(Wavefront &wave, uint32_t trap_id) {
  if (wave.in_trap_handler() || !trap_handler_resolver_) {
    return false;
  }
  const auto config = trap_handler_resolver_(wave);
  if (!config || !config->tba) {
    return false;
  }
  enter_trap_handler(wave, *config, trap_id, wave.pc);
  return true;
}

void ComputeUnitCore::retire_trap_entry_waits(Wavefront &wave) {
  if (config_.memory_wait_checks_enabled()) {
    if (auto *scoreboard = wave.memory_wait_scoreboard()) {
      scoreboard->clear();
    }
  }
  WaitFields drained{};
  for (auto counter : {WaitCounterKind::Load, WaitCounterKind::Store, WaitCounterKind::Ds,
                       WaitCounterKind::Exp, WaitCounterKind::Sample, WaitCounterKind::Bvh,
                       WaitCounterKind::Async, WaitCounterKind::Tensor, WaitCounterKind::Km}) {
    drained[static_cast<size_t>(counter)] = 0;
  }
  if (plugin_group_) {
    plugin_group_->onAmdgpuImplicitMemoryWait(wave, drained);
  }
}

bool ComputeUnitCore::deliver_rdna_alu_trap(Wavefront &wave, const TrapHandlerConfig &config) {
  if (wave.in_trap_handler()) {
    return false;
  }
  if (!wave.wait_counters().empty()) {
    // The ALU has already written its result and the resume PC has advanced.
    // Older memory must become visible before either CWSR or the guest handler.
    wave.pending_traps_ |= Wavefront::kAluTrap;
    wave.set_wait_all();
    return true;
  }
  if (config.tba) {
    // With a TBA the trap is taken whether or not the debugger or runtime
    // claims it, so retire the wave's waits as a taken S_TRAP does.
    retire_trap_entry_waits(wave);
    if (wave.instruction_execution_failed()) [[unlikely]] {
      return true;
    }
  }
  if (alu_exception_handler_ && alu_exception_handler_(wave, config.tba != 0)) {
    return true;
  }
  if (config.tba) {
    enter_trap_handler(wave, config, 0, wave.pc);
    return true;
  }
  return false;
}

void ComputeUnitCore::deliver_memory_trap(Wavefront &wave) {
  assert(wave.state() == WfState::MEMORY_TRAP);
  wave.set_state(WfState::RUNNING);
  // Hardware saves the next PC and a zero software trap ID (RDNA2 §3.11).
  if (enter_trap_handler(wave, 0)) {
    return;
  }
  wave.set_status_raw(wave.status_raw() | Wavefront::kStatusFatalHaltMask);
  if (wave.fail_pm4_submission()) {
    abort_dispatch(wave.dispatch_id());
    return;
  }
  defer_queue_exception(nullptr, wave.queue_id(), wave.process_id(), kAqlQueueApertureViolation,
                        /*clear_debug_stop_on_success=*/false,
                        /*retain_failure_for_debugger=*/false,
                        QueueExceptionDeliveryPolicy::PublishOrFail);
}

void ComputeUnitCore::enter_trap_handler(Wavefront &wave, const TrapHandlerConfig &config,
                                         uint32_t trap_id, uint64_t saved_pc) {
  if (arch() == rocjitsu::IsaFamily::Cdna2 && config_.memory_wait_checks_enabled()) {
    if (auto *scoreboard = wave.memory_wait_scoreboard()) {
      scoreboard->clear();
    }
  }
  const uint32_t saved_status = wave.status_raw();
  const auto properties = isa_properties(this->arch());
  const auto wave_state_layout = properties.wave_state_layout;
  const bool uses_split_wave_state = wave_state_layout != WaveStateLayout::Legacy;
  wave.set_ttmp(0, static_cast<uint32_t>(saved_pc));
  if (uses_split_wave_state) {
    // GFX12 trap entry carries the four-bit trap id in TTMP1[31:28].
    // GFX12.0 has a 48-bit PC and preserves SCHED_MODE in TTMP1[27:26];
    // GFX12.5 expands the PC to 57 bits and enters privileged scheduling.
    const uint32_t pc_hi_mask =
        wave_state_layout == WaveStateLayout::Gfx12_5 ? 0x01FFFFFFu : 0x0000FFFFu;
    const uint32_t sched_mode = wave_state_layout == WaveStateLayout::Gfx12
                                    ? (wave.wave_sched_mode_raw() & 0x3u) << 26
                                    : 0u;
    wave.set_ttmp(1, (static_cast<uint32_t>(saved_pc >> 32) & pc_hi_mask) | sched_mode |
                         ((trap_id & 0xFu) << 28));
    const uint32_t debug_enabled = config.debug_enabled ? (1u << 23) : 0u;
    wave.set_ttmp(11, (wave.ttmp(11) & ~(1u << 23)) | debug_enabled);
    constexpr uint16_t kWholeStatePriv = 4u | (31u << 11);
    uint32_t state_priv = 0;
    const auto state_result = read_hwreg_field(wave, kWholeStatePriv, state_priv);
    assert(state_result == HwregAccessResult::Success);
    (void)state_result;
    wave.set_ttmp(12, state_priv);
  } else {
    wave.set_ttmp(1, static_cast<uint32_t>(saved_pc >> 32) | (trap_id << 16));
  }
  // Dispatch identity. Which TTMPs carry it is architecture-specific and
  // this must not disagree with what CWSR publishes for the same wave, or
  // rocm-dbgapi correlates the stopped wave to the wrong workgroup.
  //
  // On the profiles where the SPI puts workgroup ids in TTMP6/7/9,
  // init_wavefront_regs() already seeded them at dispatch and trap entry
  // has nothing to add -- zeroing TTMP9 here destroyed one of them. The
  // rest use the gfx9 layout, TTMP8/9/10 = workgroup id x/y/z, which is
  // also what CWSR serializes (cwsr.cpp writes wg_coord into ttmp[8..10]).
  // Writing the flat wg_id() into TTMP8 disagreed with that too.
  if (!properties.uses_ttmp_workgroup_ids) {
    const auto &wg = wave.wg_coord();
    wave.set_ttmp(8, wg[0]);
    wave.set_ttmp(9, wg[1]);
    wave.set_ttmp(10, wg[2]);
  }
  if (!uses_split_wave_state) {
    wave.set_ttmp(11,
                  ((wave.queue_packet_id() & 0x1FFFFFFu) << 6) | (wave.wave_in_group() & 0x3Fu));
    uint32_t handler_status = saved_status;
    if (arch() == rocjitsu::IsaFamily::Rdna1 || arch() == rocjitsu::IsaFamily::Rdna2) {
      handler_status = gfx10_status(wave, config.enabled());
    } else if (arch_is_rdna(arch())) {
      // The guest trap ABI exposes the interrupted STATUS, including TRAP_EN
      // and live EXECZ/VCCZ fields which are synthesized by S_GETREG.
      constexpr uint16_t whole_status = 2u | (31u << 11);
      const auto result = read_hwreg_field(wave, whole_status, handler_status);
      assert(result == HwregAccessResult::Success);
      (void)result;
    }
    wave.set_ttmp(12, handler_status);
    const uint32_t debug_enabled = config.debug_enabled ? (1u << 23) : 0u;
    wave.set_ttmp(13, (wave.ttmp(13) & ~(1u << 23)) | debug_enabled);
  }
  wave.set_ttmp(14, static_cast<uint32_t>(config.tma));
  wave.set_ttmp(15, static_cast<uint32_t>(config.tma >> 32));
  wave.set_trap_id(trap_id);
  wave.set_trap_saved_status(saved_status);
  wave.set_trap_saved_exec(wave.exec());
  wave.set_trap_interrupt_sent(false);
  wave.clear_trap_exception_status();
  // A fresh handler entry owns the halt state from here on; a marker left
  // over from a previous stop would attribute this entry's HALT to an
  // s_sendmsghalt that has already been resumed past.
  wave.set_self_halted(false);
  wave.set_in_trap_handler(true);
  if (wave.supports_sleep_wakeup_credit()) {
    wave.set_sleep_cycles(0);
  }
  if (uses_split_wave_state) {
    wave.set_status_raw(saved_status | kPrivilegedStatusBit);
  }
  wave.pc = config.tba;
  if (plugin_group_) {
    plugin_group_->onAmdgpuTrapEntered(wave);
  }
}

void ComputeUnitCore::handle_memory_access_failure(Wavefront &wf, VmAccessOutcome outcome,
                                                   uint64_t issue_pc) {
  assert(outcome != VmAccessOutcome::Complete && outcome != VmAccessOutcome::Unavailable);
  // Consume the pipeline's marker now so a claimed fault cannot leave it behind.
  const Wavefront::MemoryRejection rejection = wf.take_memory_rejection();
  if (wf.instruction_execution_failed()) {
    fail_wave_instruction(
        wf, "memory instruction", issue_pc, wf.instruction_execution_error(),
        wf.instruction_execution_error_detail() ? wf.instruction_execution_error_detail() : "");
    return;
  }
  if (rejection.memviol) {
    // MEMVIOL raises no VM fault event; deliver it as the aperture violation
    // hardware reports, before the next instruction issues.
    wf.latch_memory_violation();
    wf.request_unmaskable_memory_trap();
    return;
  }
  const char *unreported = rejection.cause;
  if (!unreported && wf.address_space() && !wf.snapshot_vm_access()) {
    unreported = "address space retired during the access";
  }
  if (wf.fail_pm4_submission()) {
    abort_dispatch(wf.dispatch_id());
    return;
  }
  // Only architectural data faults belong to the runtime exception owner, and
  // only once a VM fault reporter saw them: KFD publishes them as a memory
  // violation, which ROCr pairs with that reporter's VM fault event.
  // Fetch faults are offered once at the fetch site, with their real address.
  if (outcome == VmAccessOutcome::Faulted && !unreported && memory_violation_handler_ &&
      memory_violation_handler_(wf, 0, false, issue_pc)) {
    return;
  }
  handle_terminal_vm_fault(wf, outcome, issue_pc, unreported);
}

void ComputeUnitCore::handle_terminal_vm_fault(Wavefront &wf, VmAccessOutcome outcome,
                                               uint64_t issue_pc, const char *unreported) {
  assert(outcome != VmAccessOutcome::Complete && outcome != VmAccessOutcome::Unavailable);
  if (wf.fail_pm4_submission()) {
    abort_dispatch(wf.dispatch_id());
    return;
  }
  pending_dispatch_failures_.push_back({.queue_id = wf.queue_id(),
                                        .process_id = wf.process_id(),
                                        .dispatch_id = wf.dispatch_id(),
                                        .vm_outcome = outcome,
                                        .owner = notice_owner()});
  // A revoked snapshot's reporter must not run, and VMID 0 physical memory has
  // none. Cancelling the dispatch alone, or publishing a memory-violation status
  // that waits for a VM fault event, would leave the completion waiter hanging.
  if (!unreported && outcome == VmAccessOutcome::Revoked) {
    unreported = "address space revoked during the access";
  }
  if (!unreported) {
    const std::optional<GpuVmAccess> access = wf.snapshot_vm_access();
    if (!access || !access->reports_faults()) {
      unreported = "memory fault without a VM fault reporter";
    }
  }
  if (unreported) {
    util::Logger::warn("memory access failed: ", unreported, ": process=", wf.process_id(),
                       " queue=", wf.queue_id(), " dispatch=", wf.dispatch_id(), " cu=", name(),
                       " wave=", wf.wf_id(), " pc=", std::format("{:#x}", issue_pc));
    // A queue that cannot be notified fails the engine rather than leaving
    // the cancelled dispatch's completion signal pending.
    defer_queue_exception(nullptr, wf.queue_id(), wf.process_id(), kAqlQueueWaveAbort,
                          /*clear_debug_stop_on_success=*/false,
                          /*retain_failure_for_debugger=*/false,
                          QueueExceptionDeliveryPolicy::PublishOrFail);
  }
  abort_dispatch(wf.dispatch_id());
}

void ComputeUnitCore::fail_gws_wait(Wavefront &wf, const char *reason) {
  const uint64_t failure_pc = wf.state() == WfState::GWS_WAIT ? wf.gws_wait_pc_ : wf.pc;
  util::Logger::warn(reason, ": process=", wf.process_id(), " queue=", wf.queue_id(),
                     " dispatch=", wf.dispatch_id(), " cu=", name(), " wave=", wf.wf_id(),
                     " resource=", wf.gws_wait_rid_, " pc=", std::format("{:#x}", failure_pc),
                     " gws_wait_limit=", config_.gws_wait_limit);
  const uint32_t dispatch_id = wf.dispatch_id();
  const bool pm4_failed = wf.fail_pm4_submission();
  if (!pm4_failed && !(execution_failure_handler_ && execution_failure_handler_(wf))) {
    defer_queue_exception(nullptr, wf.queue_id(), wf.process_id(), kAqlQueueWaveAbort,
                          /*clear_debug_stop_on_success=*/false,
                          /*retain_failure_for_debugger=*/false,
                          QueueExceptionDeliveryPolicy::PublishAndCancel);
  }
  if (queue_fault_sink_) {
    pending_execution_failures_.push_back(
        {wf.queue_id(), wf.process_id(), std::string(reason), notice_owner()});
  }
  const InstructionExecutionError prior_error = wf.instruction_execution_error();
  const char *prior_detail = wf.instruction_execution_error_detail();
  abort_dispatch(dispatch_id);
  // Cancellation resets the slot. Retain the failure on the original wave so
  // standalone callers can inspect it until the slot is dispatched again.
  wf.pc = failure_pc;
  wf.report_instruction_execution_error(
      prior_error == InstructionExecutionError::None ? InstructionExecutionError::GwsFailure
                                                     : prior_error,
      prior_error == InstructionExecutionError::None ? reason : prior_detail);
  if (!queue_fault_sink_ && engine()) {
    engine()->request_exit(std::string(reason), 1);
  }
}

uint64_t InstructionComputeUnitView::trap_message_address(uint32_t message) const {
  const auto config = raw_cu().trap_handler_config(raw_wavefront());
  if (!config) {
    return 0;
  }
  if (message == 0x82) {
    return config->tma >> 8; // GET_TMA supplies the address in 256-byte units.
  }
  return config->tba | (uint64_t{config->enabled()} << 63);
}

void ComputeUnitCore::maybe_reset_lds_alloc() {
  if (!has_active_wfs() && !lds_allocation_pinned()) {
    reset_lds_alloc();
  }
}

void ComputeUnitCore::wake_sleeping_workgroup(const Wavefront &issuer,
                                              std::optional<int32_t> named_barrier) {
  const auto group = barrier_wgs_.find(wg_key(issuer.dispatch_id(), issuer.wg_id()));
  if (!(issuer.status_raw() & Wavefront::kStatusInTgMask) && group == barrier_wgs_.end()) {
    return;
  }
  const uint32_t allocated_count = group == barrier_wgs_.end() ? 0 : group->second.allocated_count;
  if (named_barrier &&
      (*named_barrier < 0 || static_cast<uint32_t>(*named_barrier) > allocated_count)) {
    return;
  }
  // gfx1201 delivers a wake credit to its issuer as well as its peers. CDNA5
  // defines the other waves in the selected workgroup as recipients.
  const bool wake_issuer = arch() == rocjitsu::IsaFamily::Rdna4;
  const auto is_group_peer = [&](const auto &peer) {
    return peer && (peer.get() != &issuer || wake_issuer) && !peer->is_halted() &&
           peer->process_id() == issuer.process_id() && peer->queue_id() == issuer.queue_id() &&
           peer->dispatch_id() == issuer.dispatch_id() && peer->wg_id() == issuer.wg_id();
  };
  // CDNA5 Table 22 allows unjoined wake recipients. A SIGNAL increments the
  // barrier count without recording the signaler's identity (section 5.6.5.3).
  // Preflight the complete broadcast before waking any known members.
  if (named_barrier && *named_barrier > 0 && std::ranges::any_of(wfs_, [&](const auto &peer) {
        return is_group_peer(peer) && peer->named_barrier_id_ == 0 &&
               (peer->sleep_cycles() != 0 || !peer->sleep_wakeup());
      })) {
    issuer.report_instruction_execution_error(
        InstructionExecutionError::UnimplementedInstruction,
        "S_WAKEUP_BARRIER cannot determine a positive named barrier's wake recipients "
        "for a wave with no named barrier association");
    return;
  }
  for (const auto &peer : wfs_) {
    if (!is_group_peer(peer)) {
      continue;
    }
    // CDNA5 Table 22 includes ID 0 for waves without a joined named barrier.
    // Selecting a barrier for wakeup does not signal or release a barrier wait.
    if (named_barrier && peer->named_barrier_id_ != static_cast<uint32_t>(*named_barrier)) {
      continue;
    }
    if (issuer.supports_sleep_wakeup_credit()) {
      peer->receive_wakeup_with_credit();
    } else {
      peer->set_sleep_cycles(0);
    }
  }
}

void ComputeUnitCore::begin_workgroup(uint32_t dispatch_id, uint32_t wg_id, uint32_t wf_count,
                                      uint32_t num_named_barriers) {
  // The driver's s_icache_inv rides the launch packet, so it lands once per
  // dispatch, not once per wave: a kernel VA reused by a later dispatch still
  // sees fresh code, while the sibling waves of one dispatch keep filling a
  // shared I$ instead of cold-starting each other.
  if (inst_cache_dispatch_id_ != dispatch_id) {
    inst_cache_.invalidate_all();
    inst_cache_dispatch_id_ = dispatch_id;
  }

  const uint64_t key = wg_key(dispatch_id, wg_id);
  active_wgs_[key] = wf_count;
  if (wf_count <= 1) {
    // Single-wave workgroups are not allocated workgroup or named barriers.
    barrier_wgs_.erase(key);
    return;
  }

  auto &group = barrier_wgs_[key];
  group = {};
  group.allocated_count = std::min(num_named_barriers, kMaxNamedBarriers);
  for (auto &barrier : group.workgroup) {
    barrier.member_count = wf_count;
  }
}

std::vector<ComputeUnitCore::Rdna4CheckpointGroup>
ComputeUnitCore::rdna4_checkpoint_groups() const {
  std::vector<Rdna4CheckpointGroup> result;
  for (const auto &[key, members] : active_wgs_) {
    const auto it = barrier_wgs_.find(key);
    const bool multiwave = it != barrier_wgs_.end();
    result.push_back({wg_key_dispatch_id(key), static_cast<uint32_t>(key), members,
                      static_cast<uint8_t>(multiwave ? it->second.workgroup[0].signal_count : 0),
                      static_cast<uint8_t>(multiwave ? it->second.workgroup[1].signal_count : 0),
                      multiwave});
  }
  std::ranges::sort(result, {},
                    [](const Rdna4CheckpointGroup &g) { return wg_key(g.dispatch_id, g.wg_id); });
  return result;
}

void ComputeUnitCore::restore_rdna4_checkpoint_group(const Rdna4CheckpointGroup &group) {
  const auto key = wg_key(group.dispatch_id, group.wg_id);
  active_wgs_.emplace(key, group.live_members);
  if (group.multiwave) {
    auto &barriers = barrier_wgs_[key].workgroup;
    barriers[0] = {group.live_members, group.workgroup_signals};
    barriers[1] = {group.live_members, group.trap_signals};
  }
}

void ComputeUnitCore::named_barrier_init(Wavefront &wf, int32_t barrier_id, uint32_t member_count) {
  auto group = barrier_wgs_.find(wg_key(wf.dispatch_id(), wf.wg_id()));
  if (group == barrier_wgs_.end() || barrier_id <= 0 ||
      static_cast<uint32_t>(barrier_id) > group->second.allocated_count) {
    return;
  }

  auto &barrier = group->second.named[static_cast<uint32_t>(barrier_id)];
  if (member_count != 0) {
    barrier.member_count = member_count & 0x7fu;
  }
  // Discarding the counted signals starts a new round.
  barrier.signal_count = 0;
  ++barrier.generation;
}

void ComputeUnitCore::named_barrier_join(Wavefront &wf, int32_t barrier_id) {
  auto group = barrier_wgs_.find(wg_key(wf.dispatch_id(), wf.wg_id()));
  if (group == barrier_wgs_.end()) {
    return;
  }
  if (barrier_id == 0) {
    wf.named_barrier_id_ = 0;
    wf.barrier_complete_[kNamedBarrierBit] = false;
    if (wf.waiting_barrier_bit_ == kNamedBarrierBit) {
      wf.waiting_barrier_bit_ = Wavefront::kNoBarrierWait;
    }
    return;
  }
  if (barrier_id < 0 || static_cast<uint32_t>(barrier_id) > group->second.allocated_count) {
    return;
  }
  wf.named_barrier_id_ = static_cast<uint32_t>(barrier_id);
  wf.barrier_complete_[kNamedBarrierBit] = false;
  if (wf.waiting_barrier_bit_ == kNamedBarrierBit) {
    wf.waiting_barrier_bit_ = Wavefront::kNoBarrierWait;
  }
}

bool ComputeUnitCore::barrier_signal(Wavefront &wf, int32_t barrier_id, uint32_t member_count) {
  if (barrier_id == kClusterBarrierId || barrier_id == kClusterTrapBarrierId) {
    if (barrier_id == kClusterTrapBarrierId && !is_privileged(wf)) {
      return false;
    }
    return cluster_ ? cluster_->signal(wf, barrier_id) : false;
  }

  auto group = barrier_wgs_.find(wg_key(wf.dispatch_id(), wf.wg_id()));
  if (group == barrier_wgs_.end() || barrier_id == 0 || barrier_id < kWorkgroupTrapBarrierId) {
    return false;
  }

  BarrierCounter *barrier = nullptr;
  uint8_t completion_bit = kNamedBarrierBit;
  uint32_t named_id = 0;
  if (barrier_id > 0) {
    named_id = static_cast<uint32_t>(barrier_id);
    if (named_id > group->second.allocated_count) {
      return false;
    }
    barrier = &group->second.named[named_id];
    if (member_count != 0) {
      barrier->member_count = member_count & 0x7fu;
    }
  } else {
    if (barrier_id == kWorkgroupTrapBarrierId && !is_privileged(wf)) {
      return false;
    }
    completion_bit = static_cast<uint8_t>(-barrier_id);
    barrier = &group->second.workgroup[completion_bit - kWorkgroupBarrierBit];
  }

  if (barrier->member_count == 0) {
    return false;
  }
  const bool is_first = barrier->signal_count == 0;
  barrier->signal_count = std::min(barrier->signal_count + 1, 0x7fu);
  plugin_group_->onAmdgpuBarrierSignaled(
      wf, barrier_round(completion_bit, named_id, barrier->generation));
  if (barrier->signal_count < barrier->member_count) {
    return is_first;
  }

  finish_barrier_round(*barrier, wf.dispatch_id(), wf.wg_id(), completion_bit, named_id);
  return is_first;
}

BarrierRound ComputeUnitCore::barrier_round(uint8_t completion_bit, uint32_t named_barrier_id,
                                            uint64_t generation) {
  BarrierKind kind = BarrierKind::Workgroup;
  switch (completion_bit) {
  case kNamedBarrierBit:
    kind = BarrierKind::Named;
    break;
  case kWorkgroupBarrierBit:
  case kWorkgroupTrapBarrierBit:
    kind = BarrierKind::Workgroup;
    break;
  case kClusterBarrierBit:
  case kClusterTrapBarrierBit:
    kind = BarrierKind::Cluster;
    break;
  default:
    assert(false && "unknown barrier completion bit");
    break;
  }
  return {.kind = kind,
          .completion_bit = completion_bit,
          .named_id = kind == BarrierKind::Named ? named_barrier_id : 0,
          .generation = generation};
}

ComputeUnitCore::BarrierCompletion
ComputeUnitCore::complete_barrier(uint32_t dispatch_id, uint32_t wg_id, uint8_t completion_bit,
                                  uint64_t generation, uint32_t named_barrier_id) {
  BarrierCompletion completion;
  for (const auto &candidate : wfs_) {
    if (!candidate || candidate->is_halted() || candidate->dispatch_id() != dispatch_id ||
        candidate->wg_id() != wg_id) {
      continue;
    }
    if (completion_bit == kNamedBarrierBit && candidate->named_barrier_id_ != named_barrier_id) {
      continue;
    }
    // The bit is a flag: a wave that has not yet waited on an earlier round
    // keeps that round (CDNA5 ISA 5.6.1).
    if (!candidate->barrier_complete_[completion_bit]) {
      candidate->barrier_complete_generation_[completion_bit] = generation;
      completion.armed.push_back(candidate.get());
    }
    candidate->barrier_complete_[completion_bit] = true;
    completion.members.push_back(candidate.get());
  }
  for (auto *member : completion.members) {
    if (member->state() == WfState::BARRIER && member->waiting_barrier_bit_ == completion_bit) {
      member->barrier_complete_[completion_bit] = false;
      member->waiting_barrier_bit_ = Wavefront::kNoBarrierWait;
      member->set_state(WfState::RUNNING);
      member->set_ready_cycle(cycle_counter_);
      completion.woken.push_back(member);
    }
  }
  return completion;
}

void ComputeUnitCore::notify_barrier_complete(ExecutionPluginGroup &plugins,
                                              BarrierCompletion &completion,
                                              const BarrierRound &round) {
  if (completion.members.empty()) {
    return;
  }
  plugins.onAmdgpuBarrierRoundResolved(completion.members, completion.armed, round);
  for (auto *member : completion.woken) {
    plugins.onAmdgpuBarrierWaitPassed(*member, round);
  }
}

void ComputeUnitCore::finish_barrier_round(BarrierCounter &barrier, uint32_t dispatch_id,
                                           uint32_t wg_id, uint8_t completion_bit,
                                           uint32_t named_barrier_id) {
  barrier.signal_count = 0;
  const BarrierRound round = barrier_round(completion_bit, named_barrier_id, barrier.generation);
  ++barrier.generation;
  BarrierCompletion completion =
      complete_barrier(dispatch_id, wg_id, completion_bit, round.generation, named_barrier_id);
  notify_barrier_complete(*plugin_group_, completion, round);
  notify_barrier_released(completion.woken);
}

void ComputeUnitCore::notify_barrier_released(std::span<Wavefront *> woken) {
  if (woken.empty())
    return;
  if (externally_driven())
    barrier_resolved(woken);
  if (on_barrier_resolved_)
    on_barrier_resolved_(woken);
}

uint32_t ComputeUnitCore::barrier_state(const Wavefront &wf, int32_t barrier_id) const {
  auto group = barrier_wgs_.find(wg_key(wf.dispatch_id(), wf.wg_id()));
  const uint32_t allocation_blocks =
      group == barrier_wgs_.end() ? 0 : (group->second.allocated_count + 3) / 4;

  if (barrier_id == kClusterBarrierId || barrier_id == kClusterTrapBarrierId) {
    if (barrier_id == kClusterTrapBarrierId && !is_privileged(wf)) {
      return 0;
    }
    return cluster_ ? cluster_->state(wf, barrier_id, allocation_blocks) : 0;
  }

  if (group == barrier_wgs_.end() || barrier_id == 0 || barrier_id < kWorkgroupTrapBarrierId) {
    return 0;
  }

  if (barrier_id < 0) {
    if (barrier_id == kWorkgroupTrapBarrierId && !is_privileged(wf)) {
      return 0;
    }
    const auto &barrier = group->second.workgroup[static_cast<uint32_t>(-barrier_id - 1)];
    return pack_barrier_state(barrier.member_count, barrier.signal_count, allocation_blocks);
  }

  const uint32_t id = static_cast<uint32_t>(barrier_id);
  if (id > group->second.allocated_count) {
    return 0;
  }
  const auto &barrier = group->second.named[id];
  return pack_barrier_state(barrier.member_count, barrier.signal_count, allocation_blocks);
}

uint32_t ComputeUnitCore::read_barrier_state(Wavefront &wf, int32_t barrier_id) {
  const uint32_t state = barrier_state(wf, barrier_id);
  const uint32_t signal_count = (state >> 16) & 0x7fu;
  // A cluster round counts signals from several workgroups, whose ordering
  // plugins do not model, so reads of its count are not reported. The cluster
  // barriers also have no entry in the group's workgroup barrier array.
  if (signal_count == 0 || barrier_id == kClusterBarrierId || barrier_id == kClusterTrapBarrierId) {
    return state;
  }
  // A nonzero count implies a valid workgroup or named barrier of this group.
  auto &group = barrier_wgs_.at(wg_key(wf.dispatch_id(), wf.wg_id()));
  if (barrier_id > 0) {
    const auto named_id = static_cast<uint32_t>(barrier_id);
    plugin_group_->onAmdgpuBarrierStateRead(
        wf, barrier_round(kNamedBarrierBit, named_id, group.named[named_id].generation));
  } else {
    const auto completion_bit = static_cast<uint8_t>(-barrier_id);
    plugin_group_->onAmdgpuBarrierStateRead(
        wf, barrier_round(completion_bit, 0,
                          group.workgroup[completion_bit - kWorkgroupBarrierBit].generation));
  }
  return state;
}

void ComputeUnitCore::barrier_wait(Wavefront &wf, int32_t barrier_id) {
  uint8_t completion_bit = kNamedBarrierBit;
  if (barrier_id >= 0) {
    auto group = barrier_wgs_.find(wg_key(wf.dispatch_id(), wf.wg_id()));
    if (group == barrier_wgs_.end() || wf.named_barrier_id_ == 0 ||
        wf.named_barrier_id_ > group->second.allocated_count) {
      return;
    }
  } else {
    if (barrier_id < kClusterTrapBarrierId ||
        ((barrier_id == kWorkgroupTrapBarrierId || barrier_id == kClusterTrapBarrierId) &&
         !is_privileged(wf))) {
      return;
    }
    completion_bit = static_cast<uint8_t>(-barrier_id);
    if (completion_bit <= kWorkgroupTrapBarrierBit) {
      if (!barrier_wgs_.contains(wg_key(wf.dispatch_id(), wf.wg_id()))) {
        return;
      }
    } else if (!cluster_ || !cluster_->valid(wf, barrier_id)) {
      return;
    }
  }

  if (wf.barrier_complete_[completion_bit]) {
    wf.barrier_complete_[completion_bit] = false;
    // The joined named barrier is the one that set the named bit: joining or
    // leaving clears it.
    plugin_group_->onAmdgpuBarrierWaitPassed(
        wf, barrier_round(completion_bit, wf.named_barrier_id_,
                          wf.barrier_complete_generation_[completion_bit]));
    return;
  }
  wf.waiting_barrier_bit_ = completion_bit;
  wf.set_state(WfState::BARRIER);
}

bool ComputeUnitCore::named_barrier_leave(Wavefront &wf) {
  auto group = barrier_wgs_.find(wg_key(wf.dispatch_id(), wf.wg_id()));
  const uint32_t id = wf.named_barrier_id_;
  if (group == barrier_wgs_.end()) {
    return false;
  }
  if (id == 0) {
    return true;
  }
  if (id > group->second.allocated_count) {
    return false;
  }

  wf.named_barrier_id_ = 0;
  wf.barrier_complete_[kNamedBarrierBit] = false;
  if (wf.waiting_barrier_bit_ == kNamedBarrierBit) {
    wf.waiting_barrier_bit_ = Wavefront::kNoBarrierWait;
  }
  auto &barrier = group->second.named[id];
  if (barrier.member_count != 0) {
    --barrier.member_count;
  }
  if (barrier.signal_count >= barrier.member_count) {
    finish_barrier_round(barrier, wf.dispatch_id(), wf.wg_id(), kNamedBarrierBit, id);
  }
  return barrier.member_count == 0;
}

void ComputeUnitCore::release_wf(uint32_t dispatch_id, uint32_t wg_id,
                                 Wavefront::CpCompletionNotice notice) {
  if (capacity_event_ && notice == Wavefront::CpCompletionNotice::Send) {
    pending_capacity_change_ = true;
  }
  auto key = wg_key(dispatch_id, wg_id);
  auto group = barrier_wgs_.find(key);
  if (group != barrier_wgs_.end()) {
    const auto retire_member = [&](BarrierCounter &barrier, uint8_t completion_bit,
                                   uint32_t joined_id = 0) {
      if (barrier.member_count == 0) {
        return;
      }
      --barrier.member_count;
      if (barrier.member_count == 0 || barrier.signal_count < barrier.member_count) {
        return;
      }
      finish_barrier_round(barrier, dispatch_id, wg_id, completion_bit, joined_id);
    };

    retire_member(group->second.workgroup[0], kWorkgroupBarrierBit);
    retire_member(group->second.workgroup[1], kWorkgroupTrapBarrierBit);
  }

  auto it = active_wgs_.find(key);
  if (it != active_wgs_.end() && --it->second == 0) {
    active_wgs_.erase(it);
    barrier_wgs_.erase(key);
    // Queued rather than sent: notify_wg_complete() takes the CP's
    // hw_queue_mutex_, and this runs under the wave-state lock, which the CP
    // takes in the other order when it dispatches. WaveStateGuard delivers it
    // once the lock is dropped.
    if (notice == Wavefront::CpCompletionNotice::Send) {
      pending_wg_completions_.push_back({{dispatch_id, wg_id}, notice_owner()});
    }
  }
  // The whole workgroup's per-WG LDS region can be reclaimed once the CU has fully
  // drained and no cluster peer can still multicast into it.
  maybe_reset_lds_alloc();
}

void ComputeUnitCore::abort_workgroup(uint32_t dispatch_id, uint32_t wg_id) {
  WaveStateGuard guard(*this);
  // Roll back a workgroup that was committed via begin_workgroup() but whose peers
  // in the same clustered dispatch failed to fully dispatch. Unlike release_wf(),
  // this fires cancellation hooks but no CP completion notify. Free any
  // resident (not-yet-halted) waves belonging to this WG, drop the refcount entry,
  // and reclaim LDS if the CU is now idle and unpinned. The caller unpins the cluster
  // LDS separately (the pin is CP-side bookkeeping).
  for (const auto &wavefront : wfs_) {
    if (wavefront && !wavefront->is_halted() && wavefront->dispatch_id() == dispatch_id &&
        wavefront->wg_id() == wg_id) {
      plugin_group().onAmdgpuWavefrontCancelled(*wavefront);
      free_wavefront_resources(*wavefront);
    }
  }
  if (active_wgs_.erase(wg_key(dispatch_id, wg_id))) {
    pending_wg_withdrawals_.push_back({{dispatch_id, wg_id}, notice_owner()});
  } else {
    std::erase_if(pending_wg_completions_, [&](const auto &completion) {
      if (completion.workgroup.dispatch_id != dispatch_id ||
          completion.workgroup.workgroup_id != wg_id) {
        return false;
      }
      pending_wg_withdrawals_.push_back(completion);
      return true;
    });
  }
  barrier_wgs_.erase(wg_key(dispatch_id, wg_id));
  maybe_reset_lds_alloc();
}

void ComputeUnitCore::handle_instruction_failure(Wavefront &wf, const std::string &failure,
                                                 bool exception_claimed) {
  util::Logger::warn(failure);
  if (!wf.fail_pm4_submission()) {
    // Cancellation resets the wave before deferred exception publication. The
    // frontend may own the notification, but must not retain this incarnation.
    // A claimed illegal-instruction notification must not also publish queue abort.
    if (!exception_claimed && execution_failure_handler_) {
      (void)execution_failure_handler_(wf);
    }
    pending_dispatch_failures_.push_back({.queue_id = wf.queue_id(),
                                          .process_id = wf.process_id(),
                                          .dispatch_id = wf.dispatch_id(),
                                          .vm_outcome = std::nullopt,
                                          .owner = notice_owner()});
    if (auto *sim_engine = engine()) {
      sim_engine->request_exit(failure, /*code=*/1);
    }
  }
  // halt() follows the successful workgroup-completion path. A rejected
  // instruction instead cancels resident waves and their pending memory work.
  abort_dispatch(wf.dispatch_id());
}

void ComputeUnitCore::abort_dispatch(uint32_t dispatch_id) {
  // The outermost guard sends the withdrawals once the lock is released: the
  // caller's own when a wave of this CU faulted mid-step, else this one.
  WaveStateGuard wave_state_lock(*this);
  for (const auto &wavefront : wfs_) {
    if (wavefront && !wavefront->is_halted() && wavefront->dispatch_id() == dispatch_id) {
      plugin_group().onAmdgpuWavefrontCancelled(*wavefront);
      free_wavefront_resources(*wavefront);
    }
  }

  // Every workgroup freed here was placed and has not been reported complete:
  // those still resident, and those whose completion is queued but not yet sent.
  std::erase_if(active_wgs_, [&](const auto &entry) {
    if (wg_key_dispatch_id(entry.first) != dispatch_id) {
      return false;
    }
    pending_wg_withdrawals_.push_back(
        {{dispatch_id, static_cast<uint32_t>(entry.first)}, notice_owner()});
    return true;
  });
  std::erase_if(barrier_wgs_, [dispatch_id](const auto &entry) {
    return wg_key_dispatch_id(entry.first) == dispatch_id;
  });
  std::erase_if(pending_wg_completions_, [&](const auto &completion) {
    if (completion.workgroup.dispatch_id != dispatch_id) {
      return false;
    }
    pending_wg_withdrawals_.push_back(completion);
    return true;
  });
  maybe_reset_lds_alloc();
}

uint32_t ComputeUnitCore::idle_workgroup_capacity(uint32_t num_wfs, uint32_t lds_bytes,
                                                  uint32_t scratch_wave_limit_per_se,
                                                  uint32_t vgprs_per_wf) const {
  assert(num_wfs);
  const bool shared_ids = uses_shader_engine_scratch_ids(scratch_wave_limit_per_se);
  uint32_t slots = eligible_slot_limit(scratch_wave_limit_per_se, shared_ids);
  if (const uint32_t capacity = admission_capacity(); capacity && vgprs_per_wf) {
    // Apply the same per-SIMD packing as dispatch without reading live wave state.
    slots = static_cast<uint32_t>(place_waves(0, slots, capacity, vgprs_per_wf, slots,
                                              [](uint32_t, size_t) { return true; }));
  }
  if (shared_ids) {
    slots = std::min({slots, scratch_wave_limit_per_se, shader_engine_scratch_->waves_per_se()});
  }
  uint64_t workgroups = slots / num_wfs;
  if (lds_bytes) {
    workgroups = std::min(workgroups, uint64_t{config_.lds_size_kb} * 1024 /
                                          lds_allocation_bytes(arch(), lds_bytes));
  }
  return static_cast<uint32_t>(workgroups);
}

bool ComputeUnitCore::can_accept_workgroup(uint32_t num_wfs, uint32_t lds_bytes,
                                           uint32_t scratch_wave_limit_per_se,
                                           uint32_t vgprs_per_wf,
                                           uint32_t engine_pending_wfs) const {
  if (vgprs_per_wf > vgpr_allocation_block_size())
    return false;
  // Reject exhausted register allocations before scanning the wave slots.
  // Check SGPR register blocks.
  uint32_t free_sgpr = sgpr_file_.free_block_count();
  if (free_sgpr < num_wfs) {
    util::Logger::vm("CU ", this->name(), " can_accept_wg: REJECT free_sgpr=", free_sgpr,
                     " < num_wfs=", num_wfs);
    return false;
  }

  // Check VGPR register blocks.
  uint32_t free_vgpr = free_vgpr_blocks();
  if (free_vgpr < num_wfs) {
    util::Logger::vm("CU ", this->name(), " can_accept_wg: REJECT free_vgpr=", free_vgpr,
                     " < num_wfs=", num_wfs);
    return false;
  }

  const bool shared_ids = uses_shader_engine_scratch_ids(scratch_wave_limit_per_se);
  const uint32_t slot_limit = eligible_slot_limit(scratch_wave_limit_per_se, shared_ids);
  const uint32_t simd_capacity = vgprs_per_wf ? admission_capacity() : 0;
  size_t free_slots;
  if (!simd_capacity && slot_limit == wfs_.size()) {
    // Unrestricted placement needs only the resident count, including paused waves.
    const uint32_t active = static_cast<uint32_t>(wave_activity_.load(std::memory_order_acquire));
    assert(active <= wfs_.size());
    free_slots = wfs_.size() - active;
  } else {
    std::lock_guard lock(wave_state_mutex_);
    free_slots = place_waves(active_slot_limit_, slot_limit, simd_capacity, vgprs_per_wf, num_wfs,
                             [](uint32_t, size_t) { return true; });
  }
  if (free_slots < num_wfs) {
    util::Logger::vm("CU ", this->name(), " can_accept_wg: REJECT free_slots=", free_slots,
                     " < num_wfs=", num_wfs);
    return false;
  }
  if (shared_ids &&
      uint64_t{num_wfs} + engine_pending_wfs > free_scratch_ids(scratch_wave_limit_per_se)) {
    return false;
  }

  if (lds_bytes > 0) {
    const uint64_t aligned = lds_allocation_bytes(arch(), lds_bytes);
    uint32_t lds_capacity_bytes = config_.lds_size_kb * 1024u;
    if (next_lds_alloc_ + aligned > lds_capacity_bytes) {
      return false;
    }
  }

  return true;
}

void ComputeUnitCore::retry_paused_queue_memory(uint32_t process_id, uint32_t queue_id,
                                                bool replay_loads) {
  WaveStateGuard guard(*this);
  auto pending = [&](const auto &wave) {
    return wave && wave->process_id() == process_id && wave->queue_id() == queue_id &&
           (wave->runtime_suspended() || wave->debug_stopped()) && !wave->wait_counters().empty();
  };
  if (std::ranges::any_of(wfs_, pending)) {
    scalar_mem_pipeline_.retry_for_queue(process_id, queue_id);
    global_mem_pipeline_.retry_for_queue(process_id, queue_id);
    local_mem_pipeline_.retry_for_queue(process_id, queue_id);
    tensor_dma_pipeline_.retry_for_queue(process_id, queue_id);
    // Publish the continuation/handler state before a paused queue is inspected for CWSR.
    for (const auto &wave : wfs_) {
      if (wave && wave->process_id() == process_id && wave->queue_id() == queue_id &&
          wave->state() == WfState::MEMORY_TRAP) {
        deliver_memory_trap(*wave);
      }
    }
  }
  if (replay_loads) {
    for (const auto &wave : wfs_) {
      if (!pending(wave)) {
        continue;
      }
      // Unavailable loads have not committed register writeback or memory
      // side effects. Save their issuing PC and replay after debugger resume.
      // Side-effecting operations must finish before a context can be saved.
      (void)(scalar_mem_pipeline_.rewind_unavailable_load(*wave) ||
             global_mem_pipeline_.rewind_unavailable_load(*wave));
    }
  }
}

void ComputeUnitCore::tick_pipelines() {
  // Functional accesses normally complete at issue. Retry only pipelines
  // with retained work, avoiding four out-of-line calls on scalar-only steps.
  if (!scalar_mem_pipeline_.empty()) {
    scalar_mem_pipeline_.tick();
  }
  if (!global_mem_pipeline_.empty()) {
    global_mem_pipeline_.tick();
  }
  if (!local_mem_pipeline_.empty()) {
    local_mem_pipeline_.tick();
  }
  if (!tensor_dma_pipeline_.empty()) {
    tensor_dma_pipeline_.tick();
  }
}

// GFX11 ISA 3.3.3. Nullify before debugger probes, memory side effects, and writeback.
void ComputeUnitCore::qualify_gfx11_memory(Instruction &inst, const Wavefront &wf) {
  if (inst.data()->tag() != GLOBAL_MEM && inst.data()->tag() != LOCAL_MEM) {
    return;
  }
  auto &d = *inst.data_as<VectorMemState>();
  if (nullify_unallocated_memory_result(inst, wf)) {
    return;
  }
  if (d.tag() == LOCAL_MEM) {
    const auto *issue = inst.amdgpu_memory_issue_info();
    if (!d.gds_m0 && issue && !issue->empty() &&
        issue->counter_obligations().front().completion_class() == MemoryCompletionClass::GDS) {
      d.gds = true;
      if (d.gds_register || d.num_elems == 0 || d.gds_addresses_normalized) {
        return;
      }
      d.gds_addresses_normalized = true;
      const bool broadcast = d.atomic_op == AtomicOp::APPEND || d.atomic_op == AtomicOp::CONSUME;
      if (!broadcast) {
        d.lane_mask = d.exec_mask = d.exec_mask & -d.exec_mask;
      }
      const uint32_t base = wf.m0() >> 16;
      const uint32_t size = wf.m0() & 0xffff;
      const uint32_t bytes = d.elem_size * d.num_elems;
      auto address = [&](uint64_t captured) -> uint64_t {
        // DS address preparation includes LDS_BASE and append/consume includes M0.
        const uint64_t offset = captured - wf.lds_base() - (broadcast ? wf.m0() : 0);
        const uint64_t absolute = base + offset;
        if (d.atomic_op != AtomicOp::NONE && (absolute % d.elem_size) != 0) {
          d.ds_memviol = true;
        }
        if (offset > size || bytes > size - offset || absolute > GwsDevice::kGfx11GdsBytes ||
            bytes > GwsDevice::kGfx11GdsBytes - absolute) {
          return kInvalidLdsAddress;
        }
        return absolute;
      };
      for (uint64_t lanes = d.lane_mask; lanes; lanes &= lanes - 1) {
        const unsigned lane = std::countr_zero(lanes);
        d.per_lane_addr[lane] = address(d.per_lane_addr[lane]);
        if (d.ds2_active) {
          d.ds2_per_lane_addr[lane] = address(d.ds2_per_lane_addr[lane]);
          if (d.is_load && (d.per_lane_addr[lane] == kInvalidLdsAddress ||
                            d.ds2_per_lane_addr[lane] == kInvalidLdsAddress)) {
            d.per_lane_addr[lane] = d.ds2_per_lane_addr[lane] = kInvalidLdsAddress;
          }
        }
      }
      return;
    }
  }
  // Native DS addresses already include the workgroup base. Preserve active lanes
  // so a suppressed read writes zeros even for the second destination of a dual load.
  if (d.tag() == LOCAL_MEM && !d.lds_stack_inputs) {
    const uint32_t bytes = d.elem_size * d.num_elems;
    // Dense non-atomic requests can validate a whole address array without
    // iterating set bits. Keep lane-specific suppression for any failed check.
    if (d.atomic_op == AtomicOp::NONE && (d.lane_mask == UINT32_MAX || d.lane_mask == UINT64_MAX)) {
      const unsigned count = d.lane_mask == UINT32_MAX ? 32 : 64;
      const auto all_in_bounds = [&](const auto &addresses) {
        bool valid = true;
        for (unsigned lane = 0; lane < count; ++lane) {
          valid &= wf.contains_lds_range(addresses[lane], bytes);
        }
        return valid;
      };
      if (all_in_bounds(d.per_lane_addr) && (!d.ds2_active || all_in_bounds(d.ds2_per_lane_addr))) {
        return;
      }
    }
    for (uint64_t lanes = d.lane_mask; lanes; lanes &= lanes - 1) {
      const unsigned lane = std::countr_zero(lanes);
      if (d.atomic_op != AtomicOp::NONE && d.elem_size != 0 &&
          ((d.per_lane_addr[lane] % d.elem_size) ||
           (d.ds2_active && d.ds2_per_lane_addr[lane] % d.elem_size))) {
        d.ds_memviol = true;
      }
      const bool primary = wf.contains_lds_range(d.per_lane_addr[lane], bytes);
      const bool secondary =
          !d.ds2_active || wf.contains_lds_range(d.ds2_per_lane_addr[lane], bytes);
      if (!primary || (d.is_load && !secondary)) {
        d.ds_oob_lane_mask |= uint64_t{1} << lane;
      }
      if (d.ds2_active && (!secondary || (d.is_load && !primary))) {
        d.ds2_oob_lane_mask |= uint64_t{1} << lane;
      }
    }
  }
}

bool ComputeUnitCore::nullify_unallocated_memory_result(Instruction &inst, const Wavefront &wf) {
  const auto tag = inst.data()->tag();
  if (tag != GLOBAL_MEM && tag != LOCAL_MEM) {
    return false;
  }
  auto &d = *inst.data_as<VectorMemState>();
  // Block transfers check each enabled DWORD against the allocation independently.
  if (!d.is_load || d.lds_dst || d.is_block_transfer) {
    return false;
  }
  const auto &allocation = wf.vgpr_alloc();
  uint32_t words = d.destination_vgpr_count() + d.buffer_tfe;
  // On GFX12 the VBUFFER status register still participates in allocation
  // when the data fits exactly. LDS and FLAT have no such encoded status.
  if ((wf.cu().arch() == rocjitsu::IsaFamily::Rdna4 ||
       wf.cu().arch() == rocjitsu::IsaFamily::Cdna5) &&
      !d.buffer_tfe && d.dst_reg_base + words == allocation.base + allocation.count) {
    RegisterModifiers modifiers;
    inst.amdgpu_register_modifiers(modifiers);
    words += modifiers.buffer_tfe;
  }
  if (allocation.contains(d.dst_reg_base, words) &&
      (!d.ds2_active || allocation.contains(d.ds2_dst_reg_base, d.ds2_destination_vgpr_count()))) {
    return false;
  }
  d.exec_mask = d.lane_mask = 0;
  d.element_lane_masks.clear();
  visit_image_sample_taps(d, [](auto &tap) { tap.lane_mask = 0; });
  return true;
}

void ComputeUnitCore::qualify_cdna4_memory_destination(Instruction &inst, const Wavefront &wf) {
  if (inst.data()->tag() != GLOBAL_MEM && inst.data()->tag() != LOCAL_MEM) {
    return;
  }
  auto &d = *inst.data_as<VectorMemState>();
  if (!d.is_load || d.lds_dst) {
    return;
  }
  // CDNA4 section 3.6.1 nullifies the whole access, including a returning
  // atomic's memory update. Check before debugger probes and routing. AGPRs
  // use a separate simulator bank and have no per-wave extent here.
  const uint32_t base = d.dst_reg_base;
  // Both results of a CDNA4 dual DS operation occupy one consecutive tuple.
  const uint32_t count =
      d.destination_vgpr_count() + (d.ds2_active ? d.ds2_destination_vgpr_count() : 0);
  if (!owns_memory_result_vgprs(wf, base, count)) {
    d.exec_mask = d.lane_mask = 0;
    d.element_lane_masks.clear();
  }
}

VmAccessOutcome ComputeUnitCore::route_memory_inst(std::unique_ptr<Instruction> &inst,
                                                   Wavefront &wf, uint64_t deferred_gds_sources) {
  if (arch() == rocjitsu::IsaFamily::Cdna4) {
    qualify_cdna4_memory_destination(*inst, wf);
  }
  if (arch() == rocjitsu::IsaFamily::Rdna3 || arch() == rocjitsu::IsaFamily::Rdna3_5) {
    qualify_gfx11_memory(*inst, wf);
  }
  if (arch() == rocjitsu::IsaFamily::Rdna4 || arch() == rocjitsu::IsaFamily::Cdna5) {
    nullify_unallocated_memory_result(*inst, wf);
  }
  return route_prepared_memory_inst(inst, wf, deferred_gds_sources);
}

// Only gfx1250 partitions the shared aperture into local and distributed LDS.
static bool flat_offset_is_dds(rocjitsu::IsaFamily arch, uint64_t offset) {
  return arch == rocjitsu::IsaFamily::Cdna5 && (offset & (uint64_t{1} << 31));
}

// FLAT-to-LDS atomic alignment faults the whole wave before global translation.
// GFX1250's distributed shared segment has a distinct atomic path.
static bool flat_shared_atomic_misaligned(rocjitsu::IsaFamily arch, const VectorMemState &state,
                                          uint64_t shared_offset) {
  const bool checks_alignment =
      arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5 ||
      arch == rocjitsu::IsaFamily::Rdna4 ||
      (arch == rocjitsu::IsaFamily::Cdna5 && !flat_offset_is_dds(arch, shared_offset));
  return checks_alignment && state.atomic_op != AtomicOp::NONE && state.elem_size &&
         shared_offset % state.elem_size != 0;
}

uint8_t ComputeUnitCore::resolve_memory_route(
    Instruction &inst, Wavefront &wf, uint64_t deferred_gds_sources,
    ExecutionPluginGroup::MemoryRoutingSubscriptions subscriptions, IssueRecord *record) {
  const bool report_traffic = subscriptions.traffic || routed_memory_listener_;
  const bool report_routing = subscriptions.issue || report_traffic;
  const uint8_t decoded_route_tag = inst.data()->tag();
  bool normalized_to_local = false;
  uint64_t flat_local_lane_mask = 0;
  uint64_t flat_dds_lane_mask = 0;
  std::array<uint64_t, 64> pre_routing_address_storage;
  std::span<const uint64_t> pre_routing_addresses;
  const uint64_t shared_base =
      wf.use_wave_apertures() ? wf.shared_aperture_base() : shared_aperture_base_;
  const uint64_t shared_limit =
      wf.use_wave_apertures() ? wf.shared_aperture_limit() : shared_aperture_limit_;
  if (inst.data()->tag() == GLOBAL_MEM &&
      inst.amdgpu_memory_addressing() == MemoryAddressing::Flat && shared_base != 0) {
    auto &d = *inst.data_as<VectorMemState>();
    // The wavefront is the authority on its own width. VectorMemState::wf_size
    // is set by whoever built the state, and the DS paths leave it at its
    // default until the local pipeline backfills it -- which is after this.
    const uint32_t wf_size = wf.wf_size();
    const uint64_t scratch_lanes = d.scratch_swizzle ? d.scratch_lane_mask : 0;
    for (uint32_t lane = 0; lane < wf_size; ++lane) {
      const uint64_t lane_bit = uint64_t{1} << lane;
      if ((d.lane_mask & ~scratch_lanes & lane_bit) != 0) {
        const uint64_t address = d.per_lane_addr[lane];
        const uint64_t aperture_pointer =
            address - (flat_selects_segment_before_offset(arch()) ? d.flat_aperture_offset : 0);
        if (flat_in_shared_aperture(aperture_pointer, shared_base, shared_limit)) {
          if (flat_offset_is_dds(arch(), address - shared_base)) {
            flat_dds_lane_mask |= lane_bit;
          } else {
            flat_local_lane_mask |= lane_bit;
          }
        }
      }
    }
    // Normalize shared addresses once for both routes. The global operation
    // excludes those lanes, and retries reuse this state without rerouting.
    const uint64_t request_lanes = transpose_request_lane_mask(d, wf_size);
    const uint64_t flat_shared_lane_mask = flat_local_lane_mask | flat_dds_lane_mask;
    d.flat_local_lane_mask = flat_local_lane_mask & request_lanes;
    d.flat_dds_lane_mask = flat_dds_lane_mask & request_lanes;
    d.flat_local_oob_lane_mask = 0;
    d.lds_allocation.reset();
    if (d.flat_local_lane_mask) {
      d.lds_allocation = LdsAllocationRange::from_size(wf.lds_base(), wf.lds_size());
      d.flat_local_allocation_end = d.lds_allocation->end;
    }
    if (flat_shared_lane_mask != 0) {
      if (report_traffic) {
        std::ranges::copy_n(d.per_lane_addr.begin(), wf_size, pre_routing_address_storage.begin());
        pre_routing_addresses = {pre_routing_address_storage.data(), wf_size};
      }
      for (uint32_t lane = 0; lane < wf_size; ++lane) {
        if (flat_shared_lane_mask & (uint64_t{1} << lane)) {
          uint64_t offset = d.per_lane_addr[lane] - shared_base;
          // RDNA4 FLAT uses unsigned 17-bit LDS address math. Keep the
          // workgroup LDS base outside that wrapping calculation.
          if (arch() == rocjitsu::IsaFamily::Rdna4) {
            offset &= 0x1FFFFu;
          }
          if (d.flat_local_allocation_end &&
              (offset >= wf.lds_size() || d.elem_size > wf.lds_size() - offset)) {
            d.flat_local_oob_lane_mask |= (uint64_t{1} << lane) & request_lanes;
          }
          if (arch() == rocjitsu::IsaFamily::Rdna1 || arch() == rocjitsu::IsaFamily::Rdna2) {
            const uint64_t bytes = uint64_t{d.elem_size} * d.num_elems;
            if (!util::is_range_in_bounds(offset, bytes, wf.lds_size())) {
              d.flat_local_oob_lane_mask |= (uint64_t{1} << lane) & request_lanes;
            }
          }
          d.per_lane_addr[lane] = offset + wf.lds_base();
          const bool gfx11 =
              arch() == rocjitsu::IsaFamily::Rdna3 || arch() == rocjitsu::IsaFamily::Rdna3_5;
          if ((d.flat_local_lane_mask & (uint64_t{1} << lane)) &&
              flat_shared_atomic_misaligned(arch(), d, offset)) {
            d.ds_memviol = true;
          }
          if (gfx11) {
            if (!wf.contains_lds_range(d.per_lane_addr[lane], d.elem_size * d.num_elems)) {
              d.flat_local_oob_lane_mask |= (uint64_t{1} << lane) & request_lanes;
            }
          }
          if (d.lds_allocation && d.elem_size && (d.flat_local_lane_mask & (uint64_t{1} << lane))) {
            const uint32_t bytes = d.num_elems * d.elem_size;
            const auto retained =
                d.lds_allocation->retained_bytes(d.per_lane_addr[lane], bytes, d.elem_size);
            if (retained == 0) {
              d.flat_local_oob_lane_mask |= uint64_t{1} << lane;
            }
            if (arch() == rocjitsu::IsaFamily::Cdna2 && retained < bytes) {
              d.flat_memory_violation = true;
            }
          }
        }
      }
    }
    if (request_lanes != 0 && (request_lanes & ~flat_shared_lane_mask) == 0) {
      inst.data()->set_tag(LOCAL_MEM);
      d.wait_counter_type = WaitCounterType::LGKMCNT;
      const auto *issue = inst.amdgpu_memory_issue_info();
      if (issue) {
        for (const auto obligation : issue->counter_obligations()) {
          if (obligation.completion_class() == MemoryCompletionClass::LDS) {
            d.wait_counter_type = obligation.wait_counter_type();
            break;
          }
        }
      }
      normalized_to_local = true;
    }
  }

  if (decoded_route_tag == GLOBAL_MEM &&
      inst.amdgpu_memory_addressing() == MemoryAddressing::Flat) {
    auto &d = *inst.data_as<VectorMemState>();
    if (const auto *issue = inst.amdgpu_memory_issue_info()) {
      const uint64_t requests = transpose_request_lane_mask(d, wf.wf_size());
      const uint64_t shared = (flat_local_lane_mask | flat_dds_lane_mask) & requests;
      const auto response_domains = [&] {
        // A clipped CDNA2 private lane still returns zero on the VMEM completion bus.
        const bool vmem =
            (requests & ~shared) || (arch() == rocjitsu::IsaFamily::Cdna2 && d.scratch_lane_mask);
        return issue->for_flat_memory_domains(vmem, shared != 0);
      };
      if (flat_issues_both_counter_domains(arch(), wf.exec())) {
        d.routed_issue_info = *issue;
        if (record)
          record->routed_responses =
              MemoryPipeline::WaitCounterTokens::from_issue(response_domains());
      } else {
        d.routed_issue_info = response_domains();
      }
    }
  }

  const uint8_t route_tag = inst.data()->tag();
  if (route_tag == LOCAL_MEM && arch() == rocjitsu::IsaFamily::Rdna2 &&
      (deferred_gds_sources || report_routing) &&
      (wf.mode_raw() & Wavefront::kRdna2MemoryViolationEnable)) {
    auto &data = *inst.data_as<VectorMemState>();
    // An ordered count's M0 holds the logical wave ID, not a GDS allocation.
    if (data.gds_m0 && !data.ordered_count) {
      // GDS receives every source on the export bus before it can report an address
      // error. No wave instruction can intervene before this synchronous response.
      LocalMemPipeline::capture_gds_violations(data, wf);
      if (data.address_range_violation_lanes) {
        deferred_gds_sources = 0;
      }
    }
  }
  if (deferred_gds_sources) {
    lock_gds_sources(inst, wf, deferred_gds_sources);
  }
  // After the aperture rewrite, before the pipeline takes the instruction:
  // this is the one point at which the space, the counter, and the addresses
  // are all the ones the memory system is about to use. Built only for the
  // listener or a plugin that wants it rather than for any plugin at all,
  // because building the observation is real work on the per-instruction path
  // and most plugins have no use for it.
  if (route_tag == LOCAL_MEM && !normalized_to_local) {
    auto &data = *inst.data_as<VectorMemState>();
    if (native_ds_atomic_misaligned(data, arch(),
                                    transpose_request_lane_mask(data, wf.wf_size()))) {
      data.ds_memviol = true;
    }
  }
  if (report_routing) {
    report_routed_memory(inst, wf, route_tag, decoded_route_tag, normalized_to_local,
                         pre_routing_addresses, flat_local_lane_mask, flat_dds_lane_mask,
                         subscriptions);
  }
  return route_tag;
}

template <bool Record>
VmAccessOutcome
ComputeUnitCore::route_prepared_memory_inst(std::unique_ptr<Instruction> &inst, Wavefront &wf,
                                            uint64_t deferred_gds_sources, IssueRecord *record) {
  if (observes_memory_instruction_routing_) {
    plugin_group_->onAmdgpuRouteMemoryInstruction(*inst, wf);
  }
  if (wf.instruction_execution_failed()) {
    return VmAccessOutcome::Malformed;
  }
  const auto subscriptions = has_memory_routing_observers_
                                 ? plugin_group_->memory_routing_subscriptions(wf)
                                 : ExecutionPluginGroup::MemoryRoutingSubscriptions{};
  const bool observe_routed_access = subscriptions.issue || subscriptions.traffic;
  // Scalar and ordinary global accesses already name their pipeline. Keep
  // FLAT address scratch and observer payloads off their unobserved path.
  uint8_t route_tag = inst->data()->tag();
  if (route_tag == LOCAL_MEM ||
      (route_tag == GLOBAL_MEM && inst->amdgpu_memory_addressing() == MemoryAddressing::Flat) ||
      observe_routed_access || routed_memory_listener_ || deferred_gds_sources) {
    route_tag = resolve_memory_route(*inst, wf, deferred_gds_sources, subscriptions,
                                     Record ? record : nullptr);
  }
  if (wf.instruction_execution_failed())
    return VmAccessOutcome::Malformed;

  const auto issue = [&](auto &pipeline) {
    if constexpr (Record)
      return pipeline.issue_routed(inst, wf, observe_routed_access, record->charges);
    else
      return pipeline.issue_routed(inst, wf, observe_routed_access);
  };
  switch (route_tag) {
  case SCALAR_MEM:
    return issue(scalar_mem_pipeline_);
  case LOCAL_MEM:
    return issue(local_mem_pipeline_);
  case GLOBAL_MEM:
    return issue(global_mem_pipeline_);
  default:
    inst.reset();
    return VmAccessOutcome::Malformed;
  }
}

void Wavefront::report_undefined_behavior(std::string_view reason) const {
  cu_.report_undefined_behavior(*this, reason);
}

void ComputeUnitCore::report_static_isa_diagnostics(const Instruction &inst, Wavefront &wf) {
  const uint64_t flags = inst.flags();
  if (flags & INVALID_MFMA_BROADCAST) {
    report_undefined_behavior(wf, "invalid MFMA CBSZ/ABID broadcast controls");
  }
  // RDNA3/3.5 skip VOPD in wave64; only diagnose the qualified wave32 execution.
  if ((flags & INVALID_VOPD_OPERANDS) && wf.wf_size() == 32 && wf.exec()) {
    report_undefined_behavior(wf, "invalid VOPD operand combination");
  }
  if ((flags & INVALID_IU_MODIFIERS) && wf.exec()) {
    report_undefined_behavior(wf, "undefined IU DOT/WMMA modifiers");
  }
  if (flags & MISALIGNED_SCALAR_DATA) {
    report_undefined_behavior(wf, "misaligned scalar data tuple");
  }
  if ((flags & RESERVED_CVT_SCALE_SELECTOR) && wf.exec()) {
    report_undefined_behavior(wf, "reserved FP8/BF8 packed scale selector");
  }
  if ((flags & CHECK_CVT_SCALE_OVERLAP) && wf.exec()) {
    const RegisterAccess regs(wf);
    const auto dst = regs.destination_register(*inst.dst_operand(0));
    if (!dst) {
      return;
    }
    for (int i = 0; i < inst.num_src_operands(); ++i) {
      const auto src = regs.source_register(*inst.src_operand(i));
      if (src && src->cls == RegClass::VGPR && src->index < dst->index + dst->width &&
          dst->index < src->index + src->width) {
        report_undefined_behavior(wf, "packed scale destination overlaps a source VGPR");
        break;
      }
    }
  }
}

void ComputeUnitCore::report_undefined_behavior(const Wavefront &wf, std::string_view reason) {
  const uint64_t count = isa_diagnostic_count_.fetch_add(1, std::memory_order_relaxed) + 1;
  if (count > kMaxIsaDiagnostics) {
    return;
  }
  util::Logger::warn(std::format("isa-undefined: {} wg={} wave={} pc={:#x}: {}.", full_path(),
                                 wf.wg_id(), wf.wf_id(), wf.pc, reason));
  if (count == kMaxIsaDiagnostics) {
    util::Logger::warn("isa-undefined: further diagnostics on this CU are suppressed");
  }
}

void ComputeUnitCore::report_memory_wait(void *context,
                                         const MemoryWaitScoreboard::Hazard &hazard) {
  auto &wf = *static_cast<Wavefront *>(context);
  auto &cu = wf.raw_cu();
  const bool replay = hazard.producer.counter == WaitCounterKind::X;
  const bool observe = !replay && cu.plugin_group_->observes_register_hazards();
  auto &count = replay ? cu.xcnt_diagnostic_count_ : cu.memory_wait_diagnostic_count_;
  const bool warn = !hazard.producer.reported && ++count <= kMaxMemoryWaitDiagnostics;
  if (!warn && !observe) {
    return;
  }
  const auto max_wait =
      WaitCounterPolicy::maximum_dependency_wait(cu.arch(), hazard.producer.counter);
  const auto required = max_wait.succeeded() ? std::min(hazard.required_wait, max_wait.value())
                                             : hazard.required_wait;
  // The scoreboard stores CDNA1–4 accumulators above the ordinary VGPRs.
  RegisterRef reg = hazard.reg;
  if (reg.cls == RegClass::VGPR && reg.index >= ACC_VGPR_OFFSET &&
      arch_is_cdna_4_or_lower(cu.arch())) {
    reg.cls = RegClass::ACC_VGPR;
    reg.index -= ACC_VGPR_OFFSET;
  }
  if (observe) {
    using Dependency = RegisterHazardObservation::Dependency;
    const auto dependency = hazard.producer.export_source     ? Dependency::ExportSource
                            : hazard.producer.gds_source_lock ? Dependency::GdsSource
                                                              : Dependency::MemoryResult;
    cu.plugin_group_->onAmdgpuRegisterHazard(
        {dependency, hazard.producer.pc, hazard.consumer_pc, reg, hazard.lanes, hazard.bytes,
         hazard.write, hazard.producer.counter, required, hazard.producer.instruction,
         hazard.consumer_instruction},
        wf);
  }
  if (!warn) {
    return;
  }
  const auto model = waitcnt_model(cu.arch());
  const std::string_view counter_name =
      model.succeeded() ? wait_counter_name(hazard.producer.counter, model.value())
                        : wait_counter_name(hazard.producer.counter);
  const auto register_name = [&] {
    switch (reg.cls) {
    case RegClass::VGPR:
      return std::format("v{}", reg.index);
    case RegClass::SGPR:
      return std::format("s{}", reg.index);
    case RegClass::TTMP:
      return std::format("ttmp{}", reg.index);
    case RegClass::ACC_VGPR:
      return std::format("acc{}", reg.index);
    case RegClass::EXEC:
      return std::string("exec");
    case RegClass::VCC:
      return std::string("vcc");
    case RegClass::SCC:
      return std::string("scc");
    case RegClass::M0:
      return std::string("m0");
    case RegClass::FLAT_SCRATCH:
      return std::string("flat_scratch");
    case RegClass::PC:
      return std::string("pc");
    }
    return std::string("unknown register");
  }();
  if (replay) {
    util::Logger::warn(std::format(
        "xcnt-wait: {} wg={} wave={} pc={:#x}: overwrite of {} before the replay source from "
        "pc={:#x} is known safe to reuse. XNACK replay may need the original value. "
        "s_wait_xcnt <= {} is required; set top-level wait_checking to \"off\" "
        "(rocjitsu --wait-checking=off) to disable wait checking.",
        cu.full_path(), wf.wg_id(), wf.wf_id(), hazard.consumer_pc, register_name,
        hazard.producer.pc, required));
  } else if (hazard.producer.export_source) {
    util::Logger::warn(std::format(
        "memory-wait: {} wg={} wave={} pc={:#x}: overwrite of {} before export at pc={:#x} "
        "has finished reading it. An expcnt wait threshold <= {} is required.",
        cu.full_path(), wf.wg_id(), wf.wf_id(), hazard.consumer_pc, register_name,
        hazard.producer.pc, required));
  } else {
    util::Logger::warn(std::format(
        "memory-wait: {} wg={} wave={} pc={:#x}: {} of {} before {} from pc={:#x} is "
        "{} ({}). A wait threshold <= {} is required immediately before this access; set "
        "top-level wait_checking "
        "to \"off\" (rocjitsu --wait-checking=off) to disable wait checking.",
        cu.full_path(), wf.wg_id(), wf.wf_id(), hazard.consumer_pc,
        hazard.write ? "overwrite" : "read", register_name,
        hazard.producer.gds_source_lock ? "GDS source" : "memory result", hazard.producer.pc,
        hazard.producer.gds_source_lock ? "safe to overwrite" : "known ready", counter_name,
        required));
  }
  if (count == kMaxMemoryWaitDiagnostics) {
    util::Logger::warn(replay ? "xcnt-wait: further diagnostics on this CU are suppressed"
                              : "memory-wait: further diagnostics on this CU are suppressed");
  }
}

void ComputeUnitCore::lock_gds_sources(const Instruction &inst, Wavefront &wf, uint64_t sequence) {
  const RegisterAccess registers(wf);
  const uint64_t lanes = registers.gds_source_lanes(inst);
  auto lock = [&](RegisterRef reg, uint64_t mask) {
    MemoryWaitScoreboard::Event source{
        sequence, wf.pc, mask, reg, WaitCounterKind::Exp, MemoryWaitScoreboard::kFullDwordByteMask};
    source.gds_source_lock = true;
    wf.ensure_memory_wait_scoreboard().add(source);
  };
  if (lanes) {
    registers.for_each_gds_source(inst, [&](RegisterRef reg) { lock(reg, lanes); });
  }
  lock({RegClass::EXEC, 0, static_cast<uint8_t>(wf.wf_size() / 32)}, ~uint64_t{0});
}

void ComputeUnitCore::bind_memory_wait(MemoryWaitScoreboard &scoreboard, const Instruction &inst,
                                       Wavefront &wf) {
  const bool observe = plugin_group_->observes_register_hazards_fast(wf);
  scoreboard.bind(wf.pc, &wf, &ComputeUnitCore::report_memory_wait, observe ? &inst : nullptr);
}

void ComputeUnitCore::track_memory_wait(Instruction &inst, Wavefront &wf) {
  track_memory_wait(inst, wf, nullptr);
}

void ComputeUnitCore::track_memory_wait(Instruction &inst, Wavefront &wf,
                                        uint64_t *deferred_gds_sources) {
  using namespace waitcheck_detail;
  assert(inst.is_memory_wait_producer());
  const auto ordered_native_result = [&](WaitEventKind kind) {
    return kind == WaitEventKind::Ds ||
           (kind == WaitEventKind::VmemNoSamplerLoad && has_ordered_vmem_writeback(config_.arch));
  };
  const auto *info = inst.amdgpu_memory_issue_info();
  if (!config_.xcnt_checks_enabled() && info && info->counter_obligations().size() == 1) {
    const auto obligation = info->counter_obligations().front();
    const auto completion = obligation.completion_class();
    const bool lds = completion == MemoryCompletionClass::LDS;
    const bool unordered = completion == MemoryCompletionClass::UNORDERED;
    const bool vmem = completion == MemoryCompletionClass::VMEM;
    // SRAM ECC makes a packed D16 buffer load write full DWORDs. For a
    // built-in, single-FIFO load with one ordinary VGPR result, the usual
    // conditional lane and allocation checks suffice.
    constexpr auto packed = D16_MEMORY_DATA | DIRECT_REGISTER_ACCESSES | CONDITIONAL_MEMORY_LANES;
    constexpr auto excluded = SIMPLE_MEMORY_RESULT | MEMORY_TO_LDS | CONDITIONAL_LAST_VGPR_DEF;
    const bool ecc_buffer_load = (inst.flags() & (packed | excluded)) == packed && sram_ecc() &&
                                 vmem && inst.has_builtin_operands(config_.arch) &&
                                 info->exec_masked && !info->counts_with_empty_exec &&
                                 obligation.wait_counter_type() == WaitCounterType::LOADCNT &&
                                 inst.amdgpu_memory_kind() == MemoryKind::Load &&
                                 inst.amdgpu_memory_addressing() == MemoryAddressing::Buffer &&
                                 inst.num_dst_operands() == 1 &&
                                 inst.dst_operand(0)->decoded_whole_vgpr();
    const bool load =
        ((inst.flags() & SIMPLE_MEMORY_RESULT) && (lds || unordered || vmem)) || ecc_buffer_load;
    // A fixed-domain store with only a memory destination advances one FIFO.
    // GDS source locks, FLAT and additional DMA counters need full classification.
    const bool store = inst.amdgpu_memory_kind() == MemoryKind::Store &&
                       (inst.flags() & DIRECT_REGISTER_ACCESSES) && inst.num_dst_operands() == 1 &&
                       inst.dst_operand(0)->is_fieldless() && !inst.dst_operand(0)->is_vgpr() &&
                       ((lds && inst.amdgpu_memory_addressing() == MemoryAddressing::Lds) ||
                        ((unordered || vmem) && WaitcheckTarget::is_vmem_store(inst)));
    if (load || store) {
      const auto model = waitcnt_model(config_.arch).value();
      const bool scalar = load && unordered;
      const auto counter = scalar  ? smem_wait_counter(model)
                           : lds   ? WaitCounterKind::Ds
                           : store ? vmem_store_wait_counter(model)
                                   : WaitCounterKind::Load;
      auto &scoreboard = wf.ensure_memory_wait_scoreboard();
      if (wf.exec() == 0 && !scoreboard.counts_with_zero_exec(inst, config_.arch, counter)) {
        return;
      }
      const auto kind = scalar  ? WaitEventKind::Smem
                        : lds   ? WaitEventKind::Ds
                        : store ? WaitEventKind::VmemStore
                                : WaitEventKind::VmemNoSamplerLoad;
      bind_memory_wait(scoreboard, inst, wf);
      uint64_t lanes = ~uint64_t{0};
      if (!scalar) {
        uint64_t issue_lanes;
        if (config_.arch == rocjitsu::IsaFamily::Rdna2 ||
            (inst.flags() & CONDITIONAL_MEMORY_LANES)) {
          const auto masks = MemoryWaitScoreboard::memory_lanes(inst, wf);
          issue_lanes = masks.issue;
          lanes = masks.result;
        } else {
          lanes = info->exec_masked ? wf.memory_exec(inst)
                                    : (wf.wf_size() == 64 ? ~uint64_t{0} : uint64_t{0xffffffff});
          issue_lanes = lanes;
        }
        if (!issue_lanes && !(store && info->counts_with_empty_exec) &&
            !scoreboard.outstanding(counter)) {
          return;
        }
      }
      if ((store || ecc_buffer_load) && wf.instruction_execution_failed()) [[unlikely]] {
        return;
      }
      // Legacy VM stores share the load FIFO. Split VM stores have a dedicated
      // FIFO even when their memory effects are unordered. SMEM stays unordered.
      const uint32_t ordering_kind =
          scalar || (model == WaitcntModel::LegacyNoVscnt && counter == WaitCounterKind::Load)
              ? 0
              : uint32_t{1} << static_cast<unsigned>(kind);
      const auto sequence =
          scoreboard.issue(counter, scalar, ordering_kind, obligation.counter_increment());
      if (store || config_.memory_wait_diagnostics == MemoryWaitDiagnostics::Off) {
        return;
      }
      assert(inst.num_dst_operands() == 1);
      const auto &operand = *inst.dst_operand(0);
      if (scalar) {
        if (const auto range = resolve_scalar_register_range(
                wf, operand.encoding_value(), std::max(1, operand.size_bits() / 32))) {
          if (const auto reg = range->register_ref();
              reg && (reg->cls != RegClass::TTMP || wf.shader_can_write_ttmp())) {
            scoreboard.add(
                {sequence, wf.pc, lanes, *reg, counter, MemoryWaitScoreboard::kFullDwordByteMask});
          }
        }
      } else {
        auto reg = operand.decoded_vgpr();
        if (reg && !wf.gpr_idx_en() &&
            !(inst.flags() & (RESERVES_UNWRITTEN_VGPR | INCLUDES_UNWRITTEN_LAST_VGPR |
                              COMPACT_WAVE64_MEMORY_RESULT))) {
          reg->index +=
              reg->index < ACC_VGPR_OFFSET ? wf.vgpr_msb_for_role(operand.vgpr_msb_role()) << 8 : 0;
          if (!owns_memory_result_range(wf, wf.vgpr_alloc().base + reg->index, reg->width)) {
            reg = std::nullopt;
          }
        } else {
          reg = RegisterAccess(wf).memory_destination_register(inst, operand);
        }
        if (reg) {
          scoreboard.add(
              {sequence, wf.pc, lanes, *reg, counter, MemoryWaitScoreboard::kFullDwordByteMask},
              ordered_native_result(kind));
        }
      }
      return;
    }
  }
  const auto model = waitcnt_model(config_.arch);
  if (model.failed()) {
    return;
  }
  auto &classified = memory_wait_classification_;
  if (WaitcheckTarget::classify_events_into(inst, config_.arch, classified).failed() ||
      classified.empty()) {
    return;
  }
  std::optional<ShaderExportOperands> shader_export;
  if (has_typed_export_waits(config_.arch) && classified.front().counter == WaitCounterKind::Exp) {
    RegisterModifiers modifiers;
    inst.amdgpu_register_modifiers(modifiers);
    shader_export = modifiers.shader_export;
    if (shader_export && wf.shader_export_issue(*shader_export) != ShaderExportIssue::Accept) {
      return;
    }
  }
  auto &scoreboard = wf.ensure_memory_wait_scoreboard();
  bind_memory_wait(scoreboard, inst, wf);
  const auto xevent =
      config_.xcnt_checks_enabled()
          ? std::ranges::find(classified, WaitCounterKind::X, &ClassifiedEvent::counter)
          : classified.end();
  const bool xscalar = xevent != classified.end() && xevent->kind == WaitEventKind::Smem;
  // The qualified VMEM policy is LLVM's multi-group replay mode. MODE[25]
  // selects VMEM grouping, not whether XNACK is enabled. SMEM is independent.
  const bool track_xcnt = xevent != classified.end() && (xscalar || (wf.mode_raw() & (1u << 25)));
  // Even a single-group VMEM instruction drains preceding SMEM translations.
  if (xevent != classified.end()) {
    scoreboard.xcnt_group(xscalar);
  }
  const auto memory_lanes = MemoryWaitScoreboard::memory_lanes(inst, wf);
  const uint64_t vector_lanes = memory_lanes.result;

  // Source checks precede this pure FLAT domain calculation. Resolve admission,
  // overwrite ordering and result readiness before execution.
  const bool flat = inst.amdgpu_memory_addressing() == MemoryAddressing::Flat;
  const bool issue_both = flat && flat_issues_both_counter_domains(config_.arch, wf.exec());
  // A store occupying both counters needs the route only to track replay.
  // It has no register result whose readiness depends on the destination.
  const bool plan_routes =
      flat && (!issue_both || track_xcnt || classified.front().kind != WaitEventKind::FlatStore);
  const auto planned_flat =
      plan_routes
          ? MemoryWaitScoreboard::flat_lanes(
                inst, wf,
                wf.use_wave_apertures() ? wf.shared_aperture_base() : shared_aperture_base_,
                wf.use_wave_apertures() ? wf.shared_aperture_limit() : shared_aperture_limit_)
          : MemoryWaitScoreboard::FlatLanes{};
  const uint64_t flat_shared_lanes = planned_flat.shared;
  const uint64_t flat_requests = planned_flat.requests;
  const auto flat_counter_lanes = [&](WaitCounterKind counter) {
    return counter == WaitCounterKind::Ds ? flat_requests & flat_shared_lanes
                                          : flat_requests & ~flat_shared_lanes;
  };
  const auto issues_flat_counter = [&](WaitCounterKind counter) {
    if (!memory_lanes.issue && !scoreboard.counts_with_zero_exec(inst, config_.arch, counter)) {
      return false;
    }
    return issue_both || flat_counter_lanes(counter) != 0;
  };
  const auto is_flat_memory_counter = [&](WaitCounterKind counter) {
    return flat && (counter == WaitCounterKind::Load || counter == WaitCounterKind::Store ||
                    counter == WaitCounterKind::Ds);
  };
  if (flat && scoreboard.may_need_backpressure()) {
    for (const auto &event : classified) {
      if (!is_flat_memory_counter(event.counter) || !issues_flat_counter(event.counter)) {
        continue;
      }
      const auto maximum = WaitCounterPolicy::maximum_dependency_wait(config_.arch, event.counter);
      if (maximum.succeeded()) {
        scoreboard.backpressure(event.counter, maximum.value() + 1,
                                scoreboard.issue_units(inst, event, config_.arch));
      }
    }
  }

  auto *texel =
      inst.data() && inst.data()->tag() == GLOBAL_MEM ? inst.data_as<VectorMemState>() : nullptr;
  const std::optional<uint16_t> feedback_reg =
      texel && texel->is_load && (inst.flags() & CONDITIONAL_LAST_VGPR_DEF)
          ? std::optional{static_cast<uint16_t>(texel->dst_reg_base - wf.vgpr_alloc().base +
                                                texel->destination_vgpr_count())}
          : std::nullopt;
  struct Destination {
    RegisterRef reg;
    uint64_t lanes;
    uint8_t bytes;
  };
  // A block load can select any subset of its DWORD destinations.
  std::array<Destination, kBlockDwordCount> destinations;
  size_t num_destinations = 0;
  auto append = [&](RegisterRef reg, uint64_t lanes, uint8_t bytes) {
    if (reg.cls == RegClass::TTMP && !wf.shader_can_write_ttmp()) {
      return;
    }
    assert(num_destinations < destinations.size());
    destinations[num_destinations++] = {reg, lanes, bytes};
  };
  // Named scalar destinations such as VCC need their architectural selector,
  // even when static liveness does not include their register class.
  std::optional<RegisterRef> scalar_result;
  auto scalar_event = std::ranges::find_if(classified, [](const auto &event) {
    return event.kind == WaitEventKind::Smem || event.kind == WaitEventKind::SqMessage;
  });
  if (scalar_event != classified.end() && inst.num_dst_operands() == 1) {
    const auto *operand = inst.dst_operand(0);
    if (operand->has_register_selector() && !operand->is_fieldless()) {
      if (const auto range = resolve_scalar_register_range(
              wf, operand->encoding_value(), std::max(1, operand->size_bits() / 32))) {
        scalar_result = range->register_ref();
      }
    }
    if (scalar_result) {
      scalar_event->registers = TrackedRegisterSource::Defs;
    }
  }
  const auto defs =
      std::ranges::find(classified, TrackedRegisterSource::Defs, &ClassifiedEvent::registers);
  if (defs != classified.end()) {
    if (scalar_result) {
      append(*scalar_result, ~uint64_t{0}, MemoryWaitScoreboard::kFullDwordByteMask);
    } else {
      std::array<RegisterRef, kBlockDwordCount> registers{};
      unsigned count = 0;
      const RegisterAccess access(wf);
      RegisterModifiers modifiers;
      inst.amdgpu_register_modifiers(modifiers);
      for (int i = 0; i < inst.num_dst_operands(); ++i) {
        const auto &operand = *inst.dst_operand(i);
        if (&operand == modifiers.block_data) {
          for (uint32_t word = 0; word < kBlockDwordCount; ++word) {
            if (block_dword_enabled(wf.m0(), word)) {
              if (const auto reg = access.block_data_register(operand, word, /*write=*/true)) {
                assert(count < registers.size());
                registers[count++] = *reg;
              }
            }
          }
          continue;
        }
        const auto reg = access.memory_destination_register(inst, operand);
        if (operand.decoded_vgpr() && !reg) {
          // Completion validates every vector destination together.
          count = 0;
          break;
        }
        if (reg) {
          assert(count < registers.size());
          registers[count++] = *reg;
        }
      }
      for (unsigned i = 0; i < count; ++i) {
        const auto reg = registers[i];
        const auto lanes = reg.cls == RegClass::VGPR ? vector_lanes : ~uint64_t{0};
        for_each_memory_result_range(reg, modifiers, sram_ecc(),
                                     [&](RegisterRef range, uint8_t bytes) {
                                       if (feedback_reg && range.cls == RegClass::VGPR &&
                                           range.index + range.width - 1 == *feedback_reg) {
                                         if (--range.width) {
                                           append(range, lanes, bytes);
                                         }
                                         append({RegClass::VGPR, *feedback_reg, 1}, lanes, 0xf);
                                       } else {
                                         append(range, lanes, bytes);
                                       }
                                     });
      }
    }
  }
  // Check all writes before adding the per-route FLAT dependencies.
  const bool flat_result = defs != classified.end() && defs->kind == WaitEventKind::FlatLoad;
  if (flat && num_destinations > 0) {
    const bool gfx10_flat_result = flat_result && (config_.arch == rocjitsu::IsaFamily::Rdna1 ||
                                                   config_.arch == rocjitsu::IsaFamily::Rdna2);
    const auto vmem_write_order = !gfx10_flat_result && has_ordered_vmem_writeback(config_.arch) &&
                                          defs != classified.end() &&
                                          defs->counter == WaitCounterKind::Load
                                      ? scoreboard.ordered_write_order(*defs, config_.arch)
                                      : MemoryWaitScoreboard::kUnordered;
    const auto ds_event =
        std::ranges::find(classified, WaitCounterKind::Ds, &ClassifiedEvent::counter);
    const auto lds_write_order =
        has_ordered_flat_lds_writeback(config_.arch) && ds_event != classified.end()
            ? scoreboard.ordered_write_order(*ds_event, config_.arch)
            : MemoryWaitScoreboard::kUnordered;
    for (size_t i = 0; i < num_destinations; ++i) {
      const auto &d = destinations[i];
      if (track_xcnt && !xscalar) {
        scoreboard.xcnt_ordered_write(d.reg, d.lanes, d.bytes);
      }
      // The incoming class determines VMEM writeback ordering before its issue.
      // Shared FLAT lanes use their own DS completion class. Only architectures
      // with ordered LDS-route writeback can share that class with indexed LDS.
      const uint64_t shared_lanes = flat_result ? d.lanes & flat_shared_lanes : 0;
      scoreboard.access(d.reg, d.lanes & ~shared_lanes, d.bytes, true, vmem_write_order);
      scoreboard.access(d.reg, shared_lanes, d.bytes, true, lds_write_order);
    }
  }
  if (wf.instruction_execution_failed()) [[unlikely]] {
    return;
  }
  // FLAT's actual route determines which completion proves translation. Only
  // map X to a position issued below for this instruction: zero-EXEC operations
  // may be skipped by an empty completion queue while older X entries remain.
  const bool flat_local_route =
      flat && flat_requests != 0 && (flat_requests & ~flat_shared_lanes) == 0;
  const auto xcnt_completion_counter =
      flat_local_route ? WaitCounterKind::Ds : classified.front().counter;
  std::unique_ptr<MemoryWaitScoreboard::DeferredWrite> feedback_wait;
  if (feedback_reg && texel->has_feedback_result() &&
      config_.memory_wait_diagnostics != MemoryWaitDiagnostics::Off) {
    feedback_wait = scoreboard.defer_write({RegClass::VGPR, *feedback_reg, 1});
  }
  std::optional<WaitCounterKind> xcnt_completion;
  for (const auto &event : classified) {
    const auto counter = event.counter;
    if (wf.exec() == 0 && !scoreboard.counts_with_zero_exec(inst, config_.arch, counter)) {
      continue;
    }
    if (is_flat_memory_counter(counter) && !issues_flat_counter(counter)) {
      continue;
    }
    if (counter == WaitCounterKind::X) {
      if (track_xcnt && (xscalar || vector_lanes || scoreboard.outstanding(counter))) {
        const auto sequence = scoreboard.issue_xcnt(xcnt_completion, xscalar);
        const RegisterAccess registers(wf);
        auto add_source = [&](RegisterRef reg) {
          scoreboard.add({sequence, wf.pc, reg.cls == RegClass::VGPR ? vector_lanes : ~uint64_t{0},
                          reg, counter, MemoryWaitScoreboard::kFullDwordByteMask});
        };
        // Zero-EXEC VMEM still occupies a queue entry but has no data sources.
        if (xscalar || vector_lanes) {
          RegisterModifiers modifiers;
          inst.amdgpu_register_modifiers(modifiers);
          for (int i = 0; i < inst.num_src_operands(); ++i) {
            if (!inst.tracks_explicit_source(i)) {
              continue;
            }
            const auto *operand = inst.src_operand(i);
            if (operand && operand == modifiers.block_data) {
              // Resolve data before whole-operand ownership validation. Address
              // operands remain separate, even when they overlap masked data.
              for (uint32_t word = 0; word < kBlockDwordCount; ++word) {
                if (block_dword_enabled(wf.m0(), word)) {
                  if (const auto reg =
                          registers.block_data_register(*operand, word, /*write=*/false)) {
                    add_source(*reg);
                  }
                }
              }
            } else if (operand && operand == modifiers.buffer_resource) {
              for (const auto reg :
                   registers.buffer_resource_registers(*operand, modifiers.scalar_buffer_words)) {
                if (reg) {
                  add_source(*reg);
                }
              }
            } else if (operand) {
              if (auto reg = registers.source_register(*operand,
                                                       operand == modifiers.wordwise_source0 ||
                                                           operand == modifiers.wordwise_source1)) {
                add_source(*reg);
              }
            }
          }
          RegisterSet implicit;
          inst.implicit_uses(implicit);
          if (!implicit.none()) {
            implicit.for_each(add_source);
          }
        }
        // Changing EXEC can enable an empty request during replay. It
        // cannot make a rejected destination fit the wave's allocation.
        if (!xscalar && (vector_lanes || !wf.memory_destination_out_of_range(inst))) {
          add_source({RegClass::EXEC, 0, static_cast<uint8_t>(wf.wf_size() / 32)});
        }
      }
      continue;
    }
    // Expert scheduling dependencies are independent of completion and replay.
    if (counter == WaitCounterKind::VmVsrc || counter == WaitCounterKind::VaVdst ||
        counter == WaitCounterKind::Depctr) {
      continue;
    }
    const bool scalar = event.kind == WaitEventKind::Smem ||
                        event.kind == WaitEventKind::SqMessage ||
                        event.kind == WaitEventKind::SccWrite;
    const bool lock_gds_sources =
        checks_gds_source_lifetime(config_.arch) && counter == WaitCounterKind::Exp &&
        event.kind == WaitEventKind::Gds && info &&
        info->counter_obligations().front().completion_class() == MemoryCompletionClass::GDS &&
        RegisterAccess(wf).vgpr_results_fit_allocation(inst);
    if (!scalar && !memory_lanes.issue && !issue_both && !shader_export && !lock_gds_sources &&
        (!info || (info->exec_masked && !info->counts_with_empty_exec)) &&
        !scoreboard.outstanding(counter) && !is_flat_memory_counter(counter)) {
      continue;
    }
    const auto sequence =
        scoreboard.issue(event, config_.arch, scoreboard.issue_units(inst, event, config_.arch));
    if (counter == xcnt_completion_counter) {
      xcnt_completion = counter;
    }
    // Replay-only checking still needs completion positions to retire X, but
    // must not add result dependencies or report completion hazards.
    if (config_.memory_wait_diagnostics == MemoryWaitDiagnostics::Off) {
      continue;
    }
    if (lock_gds_sources) {
      if (config_.arch == rocjitsu::IsaFamily::Rdna2 && deferred_gds_sources &&
          inst.is_memory_op() && (wf.mode_raw() & Wavefront::kRdna2MemoryViolationEnable)) {
        *deferred_gds_sources = sequence;
      } else {
        this->lock_gds_sources(inst, wf, sequence);
      }
    }
    if (shader_export) {
      // A shader export retains EXEC and its enabled source VGPRs until EXP completion.
      const auto protect = [&](RegisterRef reg, uint64_t lanes) {
        MemoryWaitScoreboard::Event hold{
            sequence, wf.pc, lanes, reg, counter, MemoryWaitScoreboard::kFullDwordByteMask};
        hold.export_source = true;
        hold.ordered_overwrite = false;
        scoreboard.add(hold);
      };
      protect({RegClass::EXEC, 0, static_cast<uint8_t>(wf.wf_size() / 32)}, ~uint64_t{0});
      const uint64_t lanes = shader_export->source_lanes(wf.exec());
      shader_export->for_each_source(wf.num_vgprs(), [&](unsigned, uint16_t reg) {
        protect({RegClass::VGPR, reg, 1}, lanes);
      });
    }
    if (event.special_reg && MemoryWaitScoreboard::result_is_written(inst, wf)) {
      scoreboard.add({sequence, wf.pc, ~uint64_t{0}, *event.special_reg, counter,
                      MemoryWaitScoreboard::kFullDwordByteMask});
    }
    if (event.registers == TrackedRegisterSource::Defs) {
      for (size_t i = 0; i < num_destinations; ++i) {
        const auto &d = destinations[i];
        uint64_t lanes = d.lanes;
        if (event.kind == WaitEventKind::FlatLoad) {
          lanes &= counter == WaitCounterKind::Ds ? flat_shared_lanes : ~flat_shared_lanes;
        }
        MemoryWaitScoreboard::Event result{sequence, wf.pc, lanes, d.reg, counter, d.bytes};
        // FLAT's LDS-serviced lanes share native LDS's order class, so partial
        // waits retire them together. Only qualified targets also write them
        // to registers in order with native LDS results.
        if (event.kind == WaitEventKind::FlatLoad && counter == WaitCounterKind::Ds) {
          result.ordered_overwrite = has_ordered_flat_lds_writeback(config_.arch);
        }
        if (event.kind == WaitEventKind::FlatLoad && counter == WaitCounterKind::Load &&
            arch_is_cdna_4_or_lower(config_.arch)) {
          result.writeback = VmemWriteback::GenericFlat;
        }
        if (feedback_reg && d.reg.cls == RegClass::VGPR && d.reg.index == *feedback_reg) {
          const auto order = scoreboard.ordered_write_order(event, config_.arch);
          result.order = order.fifo;
          result.writeback = order.writeback;
          if (feedback_wait) {
            result.instruction = scoreboard.bound_instruction();
            feedback_wait->result = result;
            feedback_wait->ordered_native_result = ordered_native_result(event.kind);
            texel->feedback_wait = std::move(feedback_wait);
          }
        } else {
          scoreboard.add(result, ordered_native_result(event.kind));
        }
      }
    }
  }
}

// The observation's route is MemPipelineTag under another name; keep the two
// numberings pinned so a new tag cannot pick up an existing route's value.
static_assert(static_cast<uint8_t>(MemoryRoute::SCALAR) == SCALAR_MEM);
static_assert(static_cast<uint8_t>(MemoryRoute::GLOBAL) == GLOBAL_MEM);
static_assert(static_cast<uint8_t>(MemoryRoute::LOCAL) == LOCAL_MEM);

namespace {

DecodedMemorySpace decoded_memory_space(const Instruction &inst, uint8_t decoded_route_tag) {
  // The decoded addressing family stays unchanged when FLAT is routed to LDS.
  switch (inst.amdgpu_memory_addressing()) {
  case MemoryAddressing::Flat:
    return DecodedMemorySpace::FLAT;
  case MemoryAddressing::Scratch:
    return DecodedMemorySpace::SCRATCH;
  case MemoryAddressing::Lds:
  case MemoryAddressing::Gds:
  case MemoryAddressing::DirectLds:
    return DecodedMemorySpace::LOCAL;
  case MemoryAddressing::Global:
  case MemoryAddressing::Buffer:
  case MemoryAddressing::TypedBuffer:
  case MemoryAddressing::Image:
    return (inst.flags() & SMEM) ? DecodedMemorySpace::SCALAR : DecodedMemorySpace::GLOBAL;
  case MemoryAddressing::Scalar:
    return DecodedMemorySpace::SCALAR;
  case MemoryAddressing::Tensor:
  case MemoryAddressing::Cluster:
  case MemoryAddressing::None:
    break;
  }

  // Synthetic instructions may supply only their established pipeline route.
  switch (decoded_route_tag) {
  case SCALAR_MEM:
    return DecodedMemorySpace::SCALAR;
  case GLOBAL_MEM:
    return DecodedMemorySpace::GLOBAL;
  case LOCAL_MEM:
    return DecodedMemorySpace::LOCAL;
  default:
    return DecodedMemorySpace::UNKNOWN;
  }
}

} // namespace

void ComputeUnitCore::report_routed_memory(
    const Instruction &inst, Wavefront &wf, uint8_t route_tag, uint8_t decoded_route_tag,
    bool normalized_to_local, std::span<const uint64_t> pre_routing_addresses,
    uint64_t flat_local_lane_mask, uint64_t flat_dds_lane_mask,
    ExecutionPluginGroup::MemoryRoutingSubscriptions subscriptions) {
  RoutedMemoryIssue issue;
  issue.decoded_space = decoded_memory_space(inst, decoded_route_tag);
  issue.normalized_to_local = normalized_to_local;
  switch (route_tag) {
  case SCALAR_MEM: {
    const auto &state = *inst.data_as<ScalarMemState>();
    issue.route = MemoryRoute::SCALAR;
    issue.request_lane_mask = !state.memviol && state.load_dword_mask != 0;
    break;
  }
  case GLOBAL_MEM:
  case LOCAL_MEM: {
    const auto &state = *inst.data_as<VectorMemState>();
    issue.route = route_tag == LOCAL_MEM ? MemoryRoute::LOCAL : MemoryRoute::GLOBAL;
    if (state.gds_m0 || state.gds) {
      issue.decoded_space = DecodedMemorySpace::GDS;
    }
    if (state.gds_register) {
      break;
    }
    if (!state.rejects_routed_access()) {
      issue.request_lane_mask = transpose_request_lane_mask(state, wf.wf_size());
      issue.flat_local_lane_mask = flat_local_lane_mask & issue.request_lane_mask;
      issue.flat_dds_lane_mask = flat_dds_lane_mask & issue.request_lane_mask;
      issue.flat_local_oob_lane_mask = state.flat_local_oob_lane_mask;
    }
    issue.lds_allocation = state.lds_allocation;
    if (!issue.lds_allocation && route_tag == LOCAL_MEM && !state.gds_m0 && !state.gds) {
      issue.lds_allocation = LdsAllocationRange::from_size(wf.lds_base(), wf.lds_size());
    }
    if (issue.lds_allocation) {
      issue.lds_allocation->end =
          std::min<uint64_t>(issue.lds_allocation->end, wf.lds().size_bytes());
    }
    break;
  }
  default:
    // Tell consumers about unaccounted traffic, even if no pipeline takes it.
    break;
  }

  if (subscriptions.traffic || routed_memory_listener_) {
    report_routed_traffic(inst, wf, issue, decoded_route_tag, pre_routing_addresses, subscriptions);
  } else {
    plugin_group_->onAmdgpuRoutedMemoryIssue(issue, inst, wf);
  }
}

void ComputeUnitCore::report_routed_traffic(
    const Instruction &inst, Wavefront &wf, const RoutedMemoryIssue &issue,
    uint8_t decoded_route_tag, std::span<const uint64_t> pre_routing_addresses,
    ExecutionPluginGroup::MemoryRoutingSubscriptions subscriptions) {
  std::vector<ImageSampleFootprint> image_footprints;
  std::array<uint64_t, 16> scalar_element_masks;
  MemoryAccessObservation access;
  access.mnemonic = inst.mnemonic();
  access.operation = inst.amdgpu_operation();
  access.addressing = inst.amdgpu_memory_addressing();
  access.pc = wf.pc;
  access.compute_unit_id = id();
  access.dispatch_id = wf.dispatch_id();
  access.queue_id = wf.queue_id();
  access.workgroup_id = wf.wg_id();
  access.wavefront_id = wf.wf_id();
  access.process_id = wf.process_id();
  access.route = issue.route;
  access.decoded_space = issue.decoded_space;
  access.normalized_to_local = issue.normalized_to_local;
  access.request_lane_mask = issue.request_lane_mask;
  access.flat_local_lane_mask = issue.flat_local_lane_mask;
  access.flat_dds_lane_mask = issue.flat_dds_lane_mask;
  access.flat_local_oob_lane_mask = issue.flat_local_oob_lane_mask;
  access.lds_allocation = issue.lds_allocation;
  if (issue.flat_local_lane_mask && issue.lds_allocation) {
    access.flat_local_allocation_end = issue.lds_allocation->end;
  }
  access.pre_routing_addresses = pre_routing_addresses;

  switch (issue.route) {
  case MemoryRoute::SCALAR: {
    const auto &state = *inst.data_as<ScalarMemState>();
    access.is_load = state.is_load || state.translation_probe;
    access.atomic_op = state.atomic_op;
    access.mtype = state.mtype;
    access.wait_counter = state.wait_counter_type;
    access.element_size_bytes = state.elem_size;
    // An atomic is one element of elem_size bytes, matching vector atomic
    // observations; num_dwords counts its returned dwords.
    access.elements_per_lane = state.atomic_op != AtomicOp::NONE ? 1 : state.num_dwords;
    access.force_l1_bypass = state.request_force_l1_bypass;
    // A scalar access is one address, so it is a one-lane wavefront as far as
    // the memory system is concerned. Saying so lets a consumer treat both
    // routes with the same per-lane arithmetic.
    access.wavefront_size = 1;
    access.active_lane_mask = 1;
    access.architectural_exec_lane_mask = 1;
    // The pipeline skips a buffer access whose bounds mask clears every DWORD.
    // Like an out-of-range vector lane, its lane is active but not valid.
    access.valid_lane_mask = access.request_lane_mask;
    if (access.valid_lane_mask && state.atomic_op == AtomicOp::NONE &&
        state.load_dword_mask != 0xffff) {
      assert(state.num_dwords <= scalar_element_masks.size());
      auto masks = std::span(scalar_element_masks).first(state.num_dwords);
      for (size_t word = 0; word < masks.size(); ++word) {
        masks[word] = (state.load_dword_mask >> word) & 1u;
      }
      if (std::ranges::find(masks, uint64_t{0}) != masks.end()) {
        access.element_lane_masks = masks;
      }
    }
    access.addresses = std::span<const uint64_t>(&state.addr, 1);
    break;
  }
  case MemoryRoute::GLOBAL:
  case MemoryRoute::LOCAL: {
    const auto &state = *inst.data_as<VectorMemState>();
    const uint32_t wf_size = wf.wf_size();
    access.is_load = state.is_load;
    access.atomic_op = state.atomic_op;
    access.mtype = state.mtype;
    access.wait_counter = state.wait_counter_type;
    access.wavefront_size = wf_size;
    access.element_size_bytes = state.elem_size;
    access.elements_per_lane = state.num_elems;
    access.active_lane_mask = state.exec_mask;
    if (state.ordered_count) {
      access.ordered_count_result_lane_mask = state.ordered_count->result_lanes;
    }
    access.architectural_exec_lane_mask = wf.exec() & access.wavefront_lane_mask();
    if (state.gds_register) {
      // These operations update a dedicated streamout register. Keep the selected lane and counter.
      access.element_size_bytes = 0;
      access.elements_per_lane = 0;
      break;
    }
    const bool rejected = state.rejects_routed_access();
    // A prequalified synchronous fault rejects every lane before either pipeline accesses bytes.
    access.valid_lane_mask = rejected ? 0 : state.ordered_count ? state.exec_mask : state.lane_mask;
    if (state.ds_src2) {
      access.ds2_suppressed_lanes = state.ds2_oob_lane_mask;
    }
    if (!state.is_load && state.lds_per_lane_addr && !state.lds_dst) {
      access.lds_source_addresses = std::span(state.per_lane_lds_addr).first(wf_size);
    }
    if (decoded_route_tag == LOCAL_MEM && arch() == rocjitsu::IsaFamily::Cdna4 &&
        access.lds_allocation) {
      const uint32_t bytes = state.num_elems * state.elem_size;
      const auto [begin, end] = *access.lds_allocation;
      const auto suppressed = [&](const auto &addresses, uint64_t lanes) {
        uint64_t mask = state.exec_mask;
        if (bytes == 0 || bytes > end) {
          return mask;
        }
        const uint64_t last = end - bytes;
        for (; lanes; lanes &= lanes - 1) {
          const unsigned lane = std::countr_zero(lanes);
          const uint64_t address = addresses[lane];
          if (address >= begin && address <= last) {
            mask &= ~(uint64_t{1} << lane);
          }
        }
        return mask;
      };
      access.ds_suppressed_lanes = suppressed(state.per_lane_addr, access.request_lane_mask);
      if (state.ds2_active) {
        const bool second = state.has_second_ds_address(arch(), access.request_lane_mask);
        access.ds2_suppressed_lanes =
            suppressed(state.ds2_per_lane_addr, second ? access.request_lane_mask : 0);
      }
    }
    // Intersected with the requesting lanes, which is how the global pipeline
    // splits the wave: a swizzled lane that never requests costs nothing.
    access.scratch_lane_mask =
        state.scratch_swizzle ? state.scratch_lane_mask & access.request_lane_mask : 0;
    access.scratch_element_stride_bytes = state.scratch_swizzle ? state.scratch_addr_stride : 0;
    access.non_temporal = state.non_temporal;
    access.force_l1_bypass = state.request_force_l1_bypass;
    access.lds_destination = state.lds_dst;
    if (visit_image_sample_taps(state, [&](const auto &tap) {
          image_footprints.push_back({std::span(tap.addresses).first(wf_size), tap.lane_mask});
        })) {
      access.image_sample_footprints = image_footprints;
    } else {
      access.addresses = std::span<const uint64_t>(state.per_lane_addr.data(), wf_size);
    }
    if (!rejected) {
      access.element_lane_masks = state.element_lane_masks.view();
    }
    if (state.has_second_ds_address(arch(), access.request_lane_mask) || state.ds_src2) {
      access.secondary_addresses =
          std::span<const uint64_t>(state.ds2_per_lane_addr.data(), wf_size);
    }
    break;
  }
  case MemoryRoute::UNKNOWN:
    break;
  }

  if (subscriptions.traffic) {
    plugin_group_->notify_routed_memory(issue, access, inst, wf);
  } else if (subscriptions.issue) {
    plugin_group_->onAmdgpuRoutedMemoryIssue(issue, inst, wf);
  }
  // The listener hears only of an access a pipeline is about to take.
  if (routed_memory_listener_ && access.route != MemoryRoute::UNKNOWN &&
      !wf.instruction_execution_failed()) {
    routed_memory_listener_->memory_routed(access, inst, wf);
  }
}

void ComputeUnitCore::update_wf_states() {
  ++cycle_counter_;

#ifndef NDEBUG
  // A missed activity transition would otherwise leave a wave outside every
  // hot-path scan and silently prevent its dispatch from completing.
  for (size_t slot = active_slot_limit_; slot < wfs_.size(); ++slot) {
    assert((!wfs_[slot] || wfs_[slot]->is_halted()) &&
           "excluded wavefront slot must be halted or empty");
  }
  assert(waiting_wfs_ == std::ranges::count_if(wfs_, [](const auto &wf) {
           return wf && !wf->is_halted() && wf->state() != WfState::RUNNING;
         }));
#endif

  // RDNA3.5 must check FATAL_HALT even on running waves. GWS progress
  // depends on peers and must be polled independently of local waiters.
  if (waiting_wfs_ != 0 || arch() == rocjitsu::IsaFamily::Rdna3_5) {
    update_waiting_wfs();
  }
  if (gws_device_->any_parked()) {
    poll_gws_waits();
  }
  gws_step_progress_processes_.clear();
}

void ComputeUnitCore::update_waiting_wfs() {
  for (uint32_t slot = 0; slot < active_slot_limit_; ++slot) {
    auto &wf = wfs_[slot];
    if (!wf) {
      continue;
    }
    // A debugger resume can release HALT, but FATAL_HALT blocks issue even in
    // privileged mode until the host clears the architectural cause.
    if (wf->fatal_halt_pending()) {
      wf->set_debug_halted(true);
    }
    if (wf->state() == WfState::EXPORT_WAIT || wf->state() == WfState::PARAM_WAIT) {
      const bool ready =
          wf->state() == WfState::EXPORT_WAIT ? wf->export_ready() : wf->parameters_ready();
      if (ready) {
        wf->set_state(WfState::RUNNING);
      } else {
        request_functional_yield();
      }
    }
    if (wf->state() == WfState::MEMORY_TRAP) {
      deliver_memory_trap(*wf);
    } else if (wf->waitcnt_satisfied()) {
      wf->set_state(WfState::RUNNING);
      wf->set_ready_cycle(cycle_counter_);
    } else if (wf->ending_drained()) {
      wf->halt();
    }
  }

  // The first pass can retire the last waiter. No barrier can be pending then.
  if (waiting_wfs_ == 0) {
    return;
  }
  for (uint32_t slot = 0; slot < active_slot_limit_; ++slot) {
    auto &wf = wfs_[slot];
    if (!wf || !workgroup_barrier_releasable(*wf)) {
      continue;
    }
    const uint32_t did = wf->dispatch_id();
    const uint32_t wg = wf->wg_id();
    BarrierCompletion completion;
    for (uint32_t other = 0; other < active_slot_limit_; ++other) {
      auto &other_wf = wfs_[other];
      if (other_wf && other_wf->dispatch_id() == did && other_wf->wg_id() == wg &&
          other_wf->at_workgroup_barrier()) {
        completion.members.push_back(other_wf.get());
      }
    }
    // A single-instruction barrier is a split barrier whose signal and wait
    // coincide: every member signals, the round completes, and every member
    // passes its wait.
    completion.armed = completion.members;
    completion.woken = completion.members;
    auto group = barrier_wgs_.find(wg_key(did, wg));
    const uint64_t generation =
        group == barrier_wgs_.end() ? 0 : group->second.workgroup[0].generation++;
    const BarrierRound round = barrier_round(kWorkgroupBarrierBit, 0, generation);
    for (auto *bwf : completion.members) {
      plugin_group_->onAmdgpuBarrierSignaled(*bwf, round);
    }
    notify_barrier_complete(*plugin_group_, completion, round);
    for (auto *bwf : completion.members) {
      bwf->set_state(WfState::RUNNING);
      bwf->set_ready_cycle(cycle_counter_);
    }
    notify_barrier_released(completion.woken);
  }

  if (holds_placed_waves()) {
    yield_until_held_wave_launch();
  }
}

void ComputeUnitCore::yield_until_held_wave_launch() {
  // A wave held in PRE_LAUNCH runs only once an event launches it, and stays a
  // member of its workgroup's barrier meanwhile. While every other wave waits at
  // a barrier or on GWS, no step can make progress before that event runs.
  bool held = false;
  for (uint32_t slot = 0; slot < active_slot_limit_; ++slot) {
    const Wavefront *wave = wfs_[slot].get();
    if (!wave || wave->is_halted() || wave->debug_paused() || wave->status_halt()) {
      continue;
    }
    switch (wave->state()) {
    case WfState::PRE_LAUNCH:
      held = true;
      break;
    case WfState::BARRIER:
    case WfState::GWS_WAIT:
      break;
    default:
      return;
    }
  }
  if (held) {
    request_functional_yield();
  }
}

bool ComputeUnitCore::workgroup_barrier_releasable(const Wavefront &wf) const {
  if (!wf.at_workgroup_barrier()) {
    return false;
  }
  for (uint32_t slot = 0; slot < active_slot_limit_; ++slot) {
    const Wavefront *other = wfs_[slot].get();
    if (other && other->dispatch_id() == wf.dispatch_id() && other->wg_id() == wf.wg_id() &&
        other->holds_workgroup_barrier()) {
      return false;
    }
  }
  return true;
}

void ComputeUnitCore::poll_gws_waits() {
  // Poll real releases before charging the wait budget. Neither quiescence nor
  // insufficient residency is permission to release a synchronization operation.
  gws_device_->poll_waits(*this);
  bool has_waiter = false, has_other_wave = false;
  for (const auto &wave : wfs_) {
    if (!wave || wave->is_halted() || wave->debug_paused() || wave->status_halt()) {
      continue;
    }
    if (wave->state() != WfState::GWS_WAIT) {
      // Workgroup barriers cannot progress while all remaining waves are parked.
      // In a cooperative grid, sibling waves wait here for wave 0's GWS arrival.
      // A wave held in PRE_LAUNCH runs only once an event launches it, which
      // cannot happen before this CU returns to the event loop.
      has_other_wave |= wave->state() != WfState::BARRIER && wave->state() != WfState::PRE_LAUNCH;
      continue;
    }
    has_waiter = true;
    // Local progress is visible on the next step even before the quantum batch
    // is published to peers, so small budgets do not reject co-resident producers.
    if (std::ranges::find(gws_step_progress_processes_, wave->process_id()) !=
        gws_step_progress_processes_.end()) {
      wave->gws_wait_steps_ = 0;
    }
    if (config_.gws_wait_limit != 0 && ++wave->gws_wait_steps_ >= config_.gws_wait_limit) {
      fail_gws_wait(*wave, "GWS inactivity limit exceeded");
    }
  }
  if (has_waiter && !has_other_wave) {
    // Return even for unlimited quanta, without shortening a co-resident producer's
    // quantum. The drivers poll a stalled CU at the normal quantum cadence.
    gws_wait_yield_requested_ = true;
    request_functional_yield();
  }
}

AsyncInstructionWindow::AsyncInstructionWindow(ComputeUnitCore &cu, Wavefront &wf,
                                               bool has_accvgprs)
    : cu_(cu), wf_(wf), pool_(cu.async_pool()), has_accvgprs_(has_accvgprs) {}

matrix_coexecution::SharedPool &ComputeUnitCore::async_pool() {
  if (!async_pool_) {
    async_pool_ = &config_.async_resources->pool();
  }
  return *async_pool_;
}

void ComputeUnitCore::fail_wave_instruction(Wavefront &wf, std::string_view instruction,
                                            uint64_t pc, InstructionExecutionError error,
                                            std::string_view failure_detail) {
  std::string reason(instruction_execution_error_name(error));
  if (!failure_detail.empty()) {
    reason += std::format(" ({})", failure_detail);
  }
  const std::string failure = std::format(
      "CU {}: wf{} could not execute {} at pc={:#x} (pid={} qid={} dispatch={} wg={}): {}",
      this->name(), wf.wf_id(), instruction, pc, wf.process_id(), wf.queue_id(), wf.dispatch_id(),
      wf.wg_id(), reason);
  const bool exception_claimed = error == InstructionExecutionError::IllegalInstruction &&
                                 !wf.fail_pm4_submission() && illegal_inst_handler_ &&
                                 illegal_inst_handler_(wf);
  if (!exception_claimed || !wf.debug_halted()) {
    handle_instruction_failure(wf, failure, exception_claimed);
  }
}

void AsyncInstructionWindow::materialize() {
  if (materialized_) {
    return;
  }
  // Inline instructions can touch new registers before jobs finish. Allocate
  // all lazy chunks before that can race with worker register-file access.
  for (uint32_t reg = 0; reg != wf_.num_vgprs(); ++reg) {
    (void)cu_.raw_vgpr_data(wf_.vgpr_alloc().base + reg);
  }
  if (has_accvgprs_) {
    for (uint32_t reg = 256; reg != 512; ++reg) {
      (void)cu_.raw_vgpr_data(wf_.vgpr_alloc().base + reg);
    }
  }
  materialized_ = true;
}

void AsyncInstructionWindow::check_errors() {
  const std::optional<AsyncInstructionQueue::Failure> failure =
      arithmetic_ ? arithmetic_->take_error() : std::nullopt;
  if (!failure) {
    return;
  }
  stopped_ = true;
  // Finish every accepted job before reporting the first failed ticket and
  // releasing wave storage. Further failures must not replace its guest PC.
  arithmetic_->drain();
  (void)arithmetic_->take_error();
  cu_.fail_wave_instruction(wf_, std::format("asynchronous {}", failure->mnemonic), failure->pc,
                            InstructionExecutionError::MissingExecutionBackend,
                            "MMA helper unavailable after fork");
}

void ComputeUnitCore::issue_async_instruction(Wavefront *active, MmaAdmissionCache *admission,
                                              uint32_t wave_size, bool has_accvgprs) {
  // CDNA4 MFMA and the default gfx1250 allowlist have cheap encoding filters.
  // For retained dispatch bindings and legacy memory, resident non-candidates
  // use the ordinary issue body, including its fetchability and
  // debugger checks. A cache miss uses full decoding below.
  // This hint never executes a cached word or bypasses instruction validation.
  if (async_mma_policy::supported(arch())) {
    uint32_t word;
    const GpuVmAccess *vm_access = active->vm_access();
    const uint64_t pc =
        vm_access || active->process_id() ? active->vm_instruction_pc() : active->pc;
    const bool resident = vm_access ? inst_cache_.peek_word(*vm_access, pc, word)
                                    : inst_cache_.peek_word(pc, active->process_id(), word);
    if (resident) {
      if (!async_mma_policy::encoding_may_be_candidate(arch(), word)) {
        issue_instruction(active);
        if (active->is_halted()) {
          async_execution::stats.flush();
        }
        return;
      }
    }
  }
  const uint64_t full_exec = wave_size == 64 ? ~uint64_t{0} : uint64_t{0xFFFFFFFF};
  if (active->wf_size() != wave_size || active->exec() != full_exec ||
      active->vgpr_msb_mode() != 0 || active->gpr_idx_en() || debug_active() ||
      active->debug_single_step() || active->in_trap_handler() ||
      !plugin_group_->supports_async_instructions()) {
    issue_instruction_impl<true>(active, instruction_vm_snapshot_);
    return;
  }
  AsyncInstructionWindowStorage storage;
  storage.admission = admission;
  storage.has_accvgprs = has_accvgprs;
  unsigned issued = 0;
  do {
    issue_instruction_impl<true>(active, instruction_vm_snapshot_,
                                 storage.window ? &*storage.window : nullptr, &storage);
    if (!storage.window) {
      if (active->is_halted()) {
        async_execution::stats.flush();
      }
      return;
    }
    storage.window->poll();
  } while (++issued < async_execution::issue_limit() && storage.window->pending() &&
           !storage.window->stopped() && active->state() == WfState::RUNNING);
  storage.window->drain();
  if (active->is_halted()) {
    async_execution::stats.flush();
  }
}

constinit thread_local WorkerDecodeCacheScope *WorkerDecodeCacheScope::current_ = nullptr;

void ComputeUnitCore::InstructionFetchScope::borrow_worker_cache() {
  const auto &cu = *snapshot_.compute_unit;
  auto *scope = WorkerDecodeCacheScope::current_;
  if (scope && cu.uses_registry_decoder_ && cu.arch() != IsaFamily::Invalid) {
    snapshot_.worker_cache = scope->borrow({cu.arch(), cu.config_.target,
                                            cu.last_entry_pc_.load(std::memory_order_relaxed),
                                            cu.last_vmid_.load(std::memory_order_relaxed)});
  }
}

ComputeUnitCore::InstructionFetchScope::~InstructionFetchScope() {
  if (snapshot_.worker_cache) {
    WorkerDecodeCacheScope::current_ = snapshot_.worker_cache->owner;
  }
}

constinit thread_local ComputeUnitCore::InstructionVmSnapshot
    *ComputeUnitCore::instruction_vm_snapshot_ = nullptr;

RJ_NOINLINE ComputeUnitCore::InstructionVmSnapshot *&ComputeUnitCore::instruction_snapshot_slot() {
  return instruction_vm_snapshot_;
}

namespace {

// These CDNA5 SOP2 instructions read two 32-bit values and write a 32-bit
// result and SCC. Use the same arithmetic entry points as their decoded handlers.
struct ScalarIntegerOp {
  uint16_t opcode;
  decltype(&rj_internal_arith_s_add_co_i32) execute;
};

constexpr ScalarIntegerOp kScalarIntegerOps[] = {
    {cdna5::kSAddCoU32Sop2, rj_internal_arith_s_add_co_u32},
    {cdna5::kSSubCoU32Sop2, rj_internal_arith_s_sub_co_u32},
    {cdna5::kSAddCoI32Sop2, rj_internal_arith_s_add_co_i32},
    {cdna5::kSSubCoI32Sop2, rj_internal_arith_s_sub_co_i32},
    {cdna5::kSLshlB32Sop2, rj_internal_arith_s_lshl_b32},
    {cdna5::kSLshrB32Sop2, rj_internal_arith_s_lshr_b32},
    {cdna5::kSAshrI32Sop2, rj_internal_arith_s_ashr_i32},
    {cdna5::kSMinI32Sop2, rj_internal_arith_s_min_i32},
    {cdna5::kSMinU32Sop2, rj_internal_arith_s_min_u32},
    {cdna5::kSMaxI32Sop2, rj_internal_arith_s_max_i32},
    {cdna5::kSMaxU32Sop2, rj_internal_arith_s_max_u32},
    {cdna5::kSAndB32Sop2, rj_internal_arith_s_and_b32},
    {cdna5::kSOrB32Sop2, rj_internal_arith_s_or_b32},
    {cdna5::kSXorB32Sop2, rj_internal_arith_s_xor_b32},
};

constexpr auto kScalarIntegerHandlers = [] {
  std::array<decltype(ScalarIntegerOp::execute), 32> handlers{};
  for (const auto &op : kScalarIntegerOps) {
    handlers[op.opcode] = op.execute;
  }
  return handlers;
}();

struct ScalarIntegerResult {
  uint32_t value;
  uint32_t scc;
};

bool evaluate_scalar_integer(const ComputeUnitCore &cu, const Wavefront &wf, Sop2MachineInst inst,
                             uint32_t literal, ScalarIntegerResult &result) {
  assert(inst.op < kScalarIntegerHandlers.size());
  const auto arithmetic = kScalarIntegerHandlers[inst.op];
  if (!arithmetic || !wf.has_direct_sgprs(inst.sdst, 1)) {
    return false;
  }
  // An ordinary SGPR and SCC each occupy one non-aliased shadow slot.
  // Any possible overlap takes the decoded path with its full diagnostics.
  const auto &shadow = wf.memory_wait_shadow();
  const auto pending = [&](uint16_t index, bool write) {
    return shadow.test(MemoryWaitShadow::index({RegClass::SGPR, index, 1}), write);
  };
  if (pending(inst.sdst, true) ||
      shadow.test(MemoryWaitShadow::index({RegClass::SCC, 0, 1}), true)) {
    return false;
  }
  const auto read = [&](uint16_t index, uint32_t &value) {
    if (index < kFlatScratchSelectorFirst) {
      if (!wf.has_direct_sgprs(index, 1) || pending(index, false)) {
        return false;
      }
      // The caller excludes observers and has_direct_sgprs proves ownership.
      value = cu.read_sgpr_storage(wf.sgpr_alloc().base + index);
    } else if (index >= 128 && index <= 208) {
      value = static_cast<uint32_t>(*resolve_src_scalar_statically(index));
    } else if (index == 255) {
      value = literal;
    } else {
      // This includes 64-bit literals and invalid mixed literal widths.
      return false;
    }
    return true;
  };
  uint32_t a, b;
  return read(inst.ssrc0, a) && read(inst.ssrc1, b) &&
         arithmetic(cu.arithmetic_flags(), 0, &result.value, a, b, &result.scc) ==
             RJ_INTERNAL_ARITH_SUCCESS;
}

enum class DirectSopp { None, AluHint, WaitDs, WaitTensor };

// A single masked comparison rejects unrelated instructions before checking
// the exact SOPP encodings and their supported families. These encodings
// accept any immediate and have no register operands.
inline DirectSopp direct_sopp(uint32_t prefix, IsaFamily arch) {
  constexpr uint32_t delay = rdna4::build_sopp(rdna4::kSDelayAluSopp)[0];
  constexpr uint32_t wait = rdna4::build_sopp(rdna4::kSWaitAluSopp)[0];
  constexpr uint32_t ds = rdna4::build_sopp(rdna4::kSWaitDscntSopp)[0];
  constexpr uint32_t tensor = cdna5::build_sopp(cdna5::kSWaitTensorcntSopp)[0];
  static_assert(rdna4::kSDelayAluSopp == rdna3::kSDelayAluSopp &&
                rdna4::kSDelayAluSopp == rdna3_5::kSDelayAluSopp &&
                rdna4::kSDelayAluSopp == cdna5::kSDelayAluSopp);
  static_assert(rdna4::kSWaitAluSopp == rdna3::kSWaitcntDepctrSopp &&
                rdna4::kSWaitAluSopp == rdna3_5::kSWaitcntDepctrSopp &&
                rdna4::kSWaitAluSopp == cdna5::kSWaitAluSopp);
  static_assert(ds == cdna5::build_sopp(cdna5::kSWaitDscntSopp)[0]);
  static_assert(cdna5::Sopp::validate_encoding().succeeded() &&
                rdna4::Sopp::validate_encoding().succeeded());
  constexpr auto shared = ~((delay ^ wait) | (delay ^ ds) | (delay ^ tensor));
  if ((prefix & shared) != (delay & shared)) {
    return DirectSopp::None;
  }
  if (prefix == delay || prefix == wait) {
    return DirectSopp::AluHint;
  }
  if (prefix == ds && (arch == IsaFamily::Cdna5 || arch == IsaFamily::Rdna4)) {
    return DirectSopp::WaitDs;
  }
  return prefix == tensor && arch == IsaFamily::Cdna5 ? DirectSopp::WaitTensor : DirectSopp::None;
}

// Keep the counter retirement and physical wait checks out of the common
// instruction loop. All unselected counters return to no-wait.
RJ_NOINLINE void issue_gfx12_wait(Wavefront &wave, MemoryWaitScoreboard *scoreboard, DirectSopp op,
                                  uint32_t word) {
  static_assert(WaitCounters::DSCNT_MAX == WaitCounters::TENSORCNT_MAX);
  const auto threshold = static_cast<uint8_t>(word & WaitCounters::DSCNT_MAX);
  const bool ds = op == DirectSopp::WaitDs;
  if (scoreboard && threshold != WaitCounters::DSCNT_MAX) {
    scoreboard->wait(ds ? WaitCounterKind::Ds : WaitCounterKind::Tensor, threshold);
  }
  wave.wait_for(ds ? WaitTarget{.dscnt = threshold} : WaitTarget{.tensorcnt = threshold});
}

// The high nine bits identify the complete scalar binary opcode or an
// eligible SOPP, LDS or VOP3P group. These groups require an exact
// opcode and architecture match before dispatch.
enum class DirectFormat : uint8_t { None, Sopp, Lds, Integer, Wmma };

// GFX9 loads can share their high nine bits with GFX11+ stores.
constexpr auto kGfx9DirectFormats = [] {
  std::array<DirectFormat, 512> formats{};
  for (uint16_t op : {cdna4::kDsReadB32Ds, cdna4::kDsReadB64Ds, cdna4::kDsReadB128Ds}) {
    formats[cdna4::build_ds(op)[0] >> 23] = DirectFormat::Lds;
  }
  return formats;
}();

constexpr auto kDirectFormats = [] {
  std::array<DirectFormat, 512> formats{};
  formats[rdna4::build_sopp(rdna4::kSWaitAluSopp)[0] >> 23] = DirectFormat::Sopp;
  for (uint16_t op : {cdna5::kDsLoadB32Vds, cdna5::kDsLoadB64Vds, cdna5::kDsLoadB128Vds,
                      cdna5::kDsLoad2addrB32Vds, cdna5::kDsLoad2addrB64Vds,
                      cdna5::kDsLoad2addrStride64B32Vds, cdna5::kDsLoad2addrStride64B64Vds}) {
    formats[cdna5::build_vds(op)[0] >> 23] = DirectFormat::Lds;
  }
  for (uint16_t op : {cdna5::kVWmmaF3216x16x32F16Vop3p, cdna5::kVWmmaF3216x16x32Bf16Vop3p}) {
    formats[cdna5::build_vop3p(op)[0] >> 23] = DirectFormat::Wmma;
  }
  for (const auto &op : kScalarIntegerOps) {
    formats[cdna5::build_sop2(op.opcode)[0] >> 23] = DirectFormat::Integer;
  }
  return formats;
}();

} // namespace

// Resolve full-wave register banks once for both dependency checks and dense
// arithmetic. Only plain VGPR operands and canonical E8M0 scales qualify.
template <size_t Words>
bool ComputeUnitCore::try_issue_dense_cdna5_wmma(Wavefront &wave,
                                                 std::array<uint32_t, Words> words) {
  static_assert(Words == 2 || Words == 4);
  constexpr bool scaled = Words == 4;
  if (config_.arch != IsaFamily::Cdna5 || !uses_registry_decoder_ || wave.recording_issue() ||
      wave.in_trap_handler() || (wave.mode_raw() & Wavefront::VSKIP_BIT) ||
      wave.exec() != UINT32_MAX || !plugin_group_->empty() || ScopedOperandDelegate::active()) {
    return false;
  }
  const auto code =
      std::bit_cast<cdna5::Vop3pMachineInst>(std::array{words[Words - 2], words[Words - 1]});
  constexpr unsigned first = cdna5::OPR_SRC_VGPR_VGPR_MIN;
  static_assert(first == cdna5::OPR_SRC_VGPR_OR_INLINE_VGPR_MIN);
  static_assert(cdna5::Isa::WF_SIZE_MAX == 32 && !cdna5::Isa::MODE_HAS_GPR_IDX_EN);
  constexpr unsigned width = 8;
  if (code.src0 < first || code.src1 < first || code.src2 < first || code.neg || code.neg_hi ||
      (!scaled && code.opsel) || code.clamp || wave.gpr_idx_en()) {
    return false;
  }
  // The selectors exclude DPP and literal extensions. Honor any further
  // format constraints; the ordinary decoder owns rejection and diagnostics.
  if (cdna5::Vop3p::validate_encoding({}, &code, {}, cdna5::LiteralSupport::None).failed()) {
    return false;
  }
  const unsigned a = code.src0 - first + (wave.vgpr_msb_for_role(VgprMsbRole::Src0) << 8);
  const unsigned b = code.src1 - first + (wave.vgpr_msb_for_role(VgprMsbRole::Src1) << 8);
  const unsigned c = code.src2 - first + (wave.vgpr_msb_for_role(VgprMsbRole::Src2) << 8);
  const unsigned d = code.vdst + (wave.vgpr_msb_for_role(VgprMsbRole::Dst) << 8);
  const auto allocation = wave.vgpr_alloc();
  const unsigned limit = std::min<unsigned>(allocation.count, REGISTER_SET_MAX_VGPRS);
  const auto base = allocation.base;
  auto *state = config_.memory_wait_checks_enabled() ? wave.memory_wait_scoreboard() : nullptr;
  unsigned a_width = width, b_width = width;
  const uint32_t *sa = nullptr, *sb = nullptr;
  uint64_t controls = 0;
  if constexpr (scaled) {
    const auto scale = std::bit_cast<cdna5::Vop3pMachineInst>(std::array{words[0], words[1]});
    constexpr unsigned neutral = cdna5::OPR_SRC_SIMPLE_POS_INT_MIN;
    static_assert(first == cdna5::OPR_SRC_SIMPLE_VGPR_MIN);
    const unsigned fa = code.opsel, fb = (code.opsel_hi_2 << 2) | code.opsel_hi;
    // E8M0 is legal for every mixed input format. Reject other scale
    // formats, noncanonical selectors, scalar operands and reserved fields.
    if (scale.vdst || scale.neg || scale.neg_hi || scale.clamp || scale.opsel > 1 ||
        scale.opsel_hi > 1 || scale.opsel_hi_2 || (scale.src2 != neutral && scale.src2 != first) ||
        fa > 4 || fb > 4) {
      return false;
    }
    // Scale selectors use bank zero independently of the matrix MSBs.
    const auto packed = [&](unsigned selector) -> const uint32_t * {
      if (selector == neutral) {
        static constexpr auto ones = [] {
          std::array<uint32_t, 32> lanes{};
          lanes.fill(0x7f7f7f7f);
          return lanes;
        }();
        return ones.data();
      }
      if (selector < first || selector - first >= limit ||
          (state && wave.memory_wait_shadow().pending_vgpr(selector - first, 1))) {
        return nullptr;
      }
      return RegisterAccess(wave).try_bulk_read_vgpr(base + selector - first);
    };
    sa = packed(scale.src0);
    sb = packed(scale.src1);
    if (!sa || !sb) {
      return false;
    }
    const auto registers = [](unsigned format) { return format < 2 ? 16u : format < 4 ? 12u : 8u; };
    a_width = registers(fa);
    b_width = registers(fb);
    controls = fa | (fb << 3) | (scale.opsel ? RJ_INTERNAL_ARITH_WMMA_SCALE_ROW_A : 0) |
               (scale.opsel_hi ? RJ_INTERNAL_ARITH_WMMA_SCALE_ROW_B : 0);
  }
  if (std::max({a + a_width, b + b_width, c + width, d + width}) > limit) {
    return false;
  }
  if (state && !state->empty()) {
    const auto &shadow = wave.memory_wait_shadow();
    // Both EXEC halves share a shadow byte. Check a tied accumulator once.
    if (shadow.test(MemoryWaitShadow::index({RegClass::EXEC, 0, 1}), true) ||
        shadow.pending_vgpr(a, a_width) || shadow.pending_vgpr(b, b_width) ||
        shadow.pending_vgpr(c, width) || (d != c && shadow.pending_vgpr(d, width))) {
      return false;
    }
  }
  wave.begin_instruction_execution();
  wave.take_plugin_after_execute();
  ++wave.trace_inst_count_;
  wave.note_potential_execution_effect();
  if (state) {
    state->bind(wave.pc, &wave, &ComputeUnitCore::report_memory_wait);
  }
  wave.clear_pending_alu_causes();
  wave.clear_setreg_vgpr_msb_hazard();
  const bool bf16 = code.op == cdna5::kVWmmaF3216x16x32Bf16Vop3p;
  if constexpr (scaled) {
    const auto entry = [sa, sb](auto... operands) {
      return rj_internal_arith_v_wmma_scale_f32_16x16x128_f8f6f4_w32(operands..., sa, sb);
    };
    arith::exec_dense_fp_matrix<16, 8, 32>(wave, entry, arithmetic_flags(), controls, base + d,
                                           base + a, base + b, base + c, std::nullopt, UINT32_MAX,
                                           UINT32_MAX, a_width, b_width);
  } else {
    const auto entry = bf16 ? rj_internal_arith_v_wmma_f32_16x16x32_bf16_w32
                            : rj_internal_arith_v_wmma_f32_16x16x32_f16_w32;
    arith::exec_dense_fp_matrix<8, 8, 32>(wave, entry, arithmetic_flags(), 0, base + d, base + a,
                                          base + b, base + c, std::nullopt);
  }
  if (wave.instruction_execution_failed()) [[unlikely]] {
    if (wave.instruction_execution_error_detail()) {
      execution_failure_detail_ = wave.instruction_execution_error_detail();
    }
    const auto name = scaled ? "v_wmma_scale_f32_16x16x128_f8f6f4"
                      : bf16 ? "v_wmma_f32_16x16x32_bf16"
                             : "v_wmma_f32_16x16x32_f16";
    fail_wave_instruction(wave, name, wave.pc, wave.instruction_execution_error(),
                          std::exchange(execution_failure_detail_, {}));
    return true;
  }
  record_gws_instruction_progress(wave.process_id());
  wave.pc += Words * sizeof(uint32_t);
  return true;
}

template <bool EnableAsync, bool RetainedSync, bool Record>
[[gnu::always_inline]] inline ComputeUnitCore::IssueOutcome ComputeUnitCore::issue_instruction_impl(
    Wavefront *const active, InstructionVmSnapshot *&snapshot_slot,
    MaybeAsyncWindow<EnableAsync> window, MaybeAsyncWindowStorage<EnableAsync> storage,
    IssueRecord *record) {
  static_assert(!RetainedSync || !EnableAsync);
  assert(!RetainedSync || (active->vm_access() && gpu_vm_ && !active->pending_traps_));
  const uint32_t vmid = active->process_id();
  const auto drain_async_window = [&]() {
    if constexpr (EnableAsync) {
      if (window) {
        window->drain();
      }
    }
  };

  if (!RetainedSync && active->pending_traps_) [[unlikely]] {
    // A completed FLAT exception interrupts between instructions. An enabled CDNA2
    // range exception enters a configured shader. A private atomic on GFX11+
    // must also reach the queue or debugger when no shader can take the trap.
    if (active->memory_trap_pending()) {
      const auto config = trap_handler_resolver_ ? trap_handler_resolver_(*active) : std::nullopt;
      const bool enters = config && config->tba && !active->in_trap_handler();
      const bool unmaskable = active->pending_traps_ & Wavefront::kUnmaskableMemoryTrap;
      if (enters || unmaskable) {
        drain_async_window();
        if (!active->wait_counters().empty()) {
          active->set_wait_all();
          return IssueOutcome::NotIssued;
        }
      }
      active->pending_traps_ &= ~(Wavefront::kMemoryShaderTrap | Wavefront::kUnmaskableMemoryTrap);
      if (enters) {
        enter_trap_handler(*active, *config, 0, active->pc);
        return IssueOutcome::NotIssued;
      }
      if (unmaskable) {
        if (active->fail_pm4_submission()) {
          abort_dispatch(active->dispatch_id());
        } else if (!(aperture_violation_handler_ && aperture_violation_handler_(*active))) {
          const bool claimed = defer_queue_exception(
              nullptr, active->queue_id(), active->process_id(), kAqlQueueApertureViolation, false,
              false, QueueExceptionDeliveryPolicy::PublishAndCancel);
          handle_instruction_failure(*active, "unhandled FLAT private atomic memory violation",
                                     claimed);
        }
        return IssueOutcome::NotIssued;
      }
    }

    if (active->alu_trap_pending()) {
      active->pending_traps_ &= ~Wavefront::kAluTrap;
      if (const auto config = trap_handler_config(*active); config && config->enabled()) {
        drain_async_window();
        if (deliver_rdna_alu_trap(*active, *config)) {
          if (active->instruction_execution_failed()) [[unlikely]] {
            const char *detail = active->instruction_execution_error_detail();
            fail_wave_instruction(*active, "ALU trap entry", active->pc,
                                  active->instruction_execution_error(), detail ? detail : "");
          }
          return IssueOutcome::NotIssued;
        }
      }
    }
  }

  std::optional<GpuVmAccess> fresh_vm_access;
  const GpuVmAccess *vm_access = active->vm_access();
  const bool using_retained_vm_access = vm_access != nullptr;
  const bool retained_fetch = RetainedSync || (using_retained_vm_access && gpu_vm_ != nullptr);
  InstructionVmSnapshot *snapshot = snapshot_slot;
  // A callback may recursively issue another wave. Keep its fetch from
  // replacing the snapshot borrowed by this instruction's later debug probes.
  ScopedInstructionVmSnapshot nested_scope(snapshot_slot, nullptr);
  // Retained waves with a VM can fetch directly. The cache still checks
  // admission on each fetch, including revocation of the retained snapshot.
  if (!retained_fetch && (vmid != 0 || active->address_space())) [[unlikely]] {
    if (gpu_vm_ == nullptr) {
      drain_async_window();
      util::Logger::vm("CU ", this->name(), ": wf", active->wf_id(), " HALT(MissingGpuVm) pc=0x",
                       std::hex, active->pc, std::dec, " vmid=", vmid);
      handle_terminal_vm_fault(*active, VmAccessOutcome::Faulted, active->pc,
                               "translated wave has no GPU VM");
      return IssueOutcome::NotIssued;
    }
    const AddressSpaceHandle address_space = active->address_space();
    if (snapshot && snapshot->compute_unit == this) {
      auto &cached = *snapshot;
      if (cached.owner != gpu_vm_ || cached.address_space != address_space || cached.vmid != vmid ||
          !cached.access || !cached.access->is_current()) {
        cached.access =
            address_space ? gpu_vm_->snapshot(address_space) : gpu_vm_->snapshot_vmid(vmid);
        cached.owner = gpu_vm_;
        cached.address_space = address_space;
        cached.vmid = vmid;
      }
      if (cached.access) {
        vm_access = &*cached.access;
      }
    } else {
      fresh_vm_access =
          address_space ? gpu_vm_->snapshot(address_space) : gpu_vm_->snapshot_vmid(vmid);
      if (fresh_vm_access) {
        vm_access = &*fresh_vm_access;
      }
    }
    if (!vm_access) {
      drain_async_window();
      util::Logger::vm("CU ", this->name(), ": wf", active->wf_id(),
                       " HALT(StaleAddressSpace) pc=0x", std::hex, active->pc, std::dec,
                       " vmid=", vmid);
      handle_terminal_vm_fault(*active, VmAccessOutcome::Faulted, active->pc,
                               "address space retired before fetch");
      return IssueOutcome::NotIssued;
    }
    if (!active->same_execution_root(*vm_access)) {
      drain_async_window();
      handle_terminal_vm_fault(*active, VmAccessOutcome::Revoked, active->pc,
                               "address space root replaced before fetch");
      return IssueOutcome::NotIssued;
    }
  }
  const bool vm_address_space = retained_fetch || vm_access != nullptr;
  const uint64_t fetch_pc = vm_address_space ? active->vm_instruction_pc() : active->pc;

  // A complete first fetch initializes all but the optional MIMG extension.
  std::array<rj_code_binary_inst_t, DecodedInstructionCache::kNumWords> words;
  words.back() = 0;
  constexpr uint32_t kFirstFetchBytes = InstructionCache::kFetchBytes;
  constexpr uint32_t kFirstFetchWords = kFirstFetchBytes / sizeof(words[0]);
  static_assert(kFirstFetchWords + 1 == words.size());
  const bool debugger_active = !RetainedSync && debug_active();
  if (!debugger_active) {
    sync_inst_cache_debug_epoch();
  }
  const auto fetch = [&](uint64_t pc, uint32_t * dst, uint32_t byte_count)
      __attribute__((always_inline)) {
    if (vm_address_space) {
      if (debugger_active) {
        return vm_access->read(pc, {reinterpret_cast<std::byte *>(dst), byte_count},
                               VmAccessKind::Execute);
      }
      return inst_cache_.fetch(*vm_access, pc, reinterpret_cast<uint8_t *>(dst), byte_count);
    }
    if (debugger_active) {
      for (uint32_t word = 0; word < byte_count / sizeof(*dst); ++word) {
        dst[word] = memory_->fetch32(pc + word * sizeof(*dst));
      }
    } else {
      inst_cache_.fetch(*memory_, pc, reinterpret_cast<uint8_t *>(dst), byte_count);
    }
    return VmAccessOutcome::Complete;
  };
  // Keep the normal translated window's length visible at the cache hit.
  // The general fetch also handles debugger reads and single-word probes.
  VmAccessOutcome fetch_outcome =
      vm_address_space && !debugger_active
          ? inst_cache_.fetch(*vm_access, fetch_pc, reinterpret_cast<uint8_t *>(words.data()))
          : fetch(fetch_pc, words.data(), kFirstFetchBytes);
  if (active->prefetch_lines_ && !debugger_active && fetch_outcome == VmAccessOutcome::Complete) {
    constexpr uint64_t line = InstructionCache::kLineSize;
    const uint64_t current = fetch_pc & ~(line - 1);
    if (active->last_prefetch_line_ != current) {
      active->last_prefetch_line_ = current;
      for (uint32_t n = 1; n <= active->prefetch_lines_; ++n) {
        const uint64_t next = current + n * line;
        if (next / GpuMemory::PAGE_SIZE != current / GpuMemory::PAGE_SIZE) {
          break;
        }
        uint32_t ignored;
        if (fetch(next, &ignored, sizeof(ignored)) != VmAccessOutcome::Complete) {
          break;
        }
      }
    }
  }
  if (fetch_outcome == VmAccessOutcome::Complete &&
      instruction_fetch_bytes(arch(), words[0]) > kFirstFetchBytes) {
    fetch_outcome = fetch(fetch_pc + kFirstFetchBytes, &words.back(), sizeof(words.back()));
  }

  if (fetch_outcome != VmAccessOutcome::Complete) [[unlikely]] {
    drain_async_window();
    if (fetch_outcome == VmAccessOutcome::Revoked) {
      // Invalidation deliberately revokes pinned snapshots. Drop this wave's
      // retained fast path so the next issue can capture the new translation
      // epoch, or report a terminal fault if the binding is gone.
      if (using_retained_vm_access) {
        active->set_vm_access({});
      }
      request_functional_yield();
      return IssueOutcome::NotIssued;
    }
    if (fetch_outcome == VmAccessOutcome::Unavailable) {
      request_functional_yield();
      return IssueOutcome::NotIssued;
    }
    if (fetch_outcome == VmAccessOutcome::Faulted && memory_violation_handler_ &&
        memory_violation_handler_(*active, fetch_pc, false, active->pc)) {
      return IssueOutcome::NotIssued;
    }
    util::Logger::vm("CU ", this->name(), ": wf", active->wf_id(),
                     " HALT(InstructionVmAccess) pc=0x", std::hex, active->pc, std::dec,
                     " vmid=", vmid, " outcome=", static_cast<unsigned>(fetch_outcome));
    handle_terminal_vm_fault(*active, fetch_outcome, active->pc);
    return IssueOutcome::NotIssued;
  }

  // A clocked driver needs the full issue record, including routed responses.
  if constexpr (!EnableAsync && !Record && !util::Logger::group_enabled(util::Logger::GROUP_VM)) {
    // Keep register and counter handling outside the common dispatch loop.
    const auto try_direct = [](ComputeUnitCore &cu, Wavefront &wf, const decltype(words) &encoding,
                               DirectFormat format) RJ_NOINLINE {
      const uint32_t prefix = encoding[0] & 0xffff0000u;
      if (format == DirectFormat::Lds) {
        // GFX9, GFX11 and GFX12 share these ordinary one-address LDS loads.
        // Match the format and zero reserved, GDS, and unused data fields.
        // The transfer helper checks the opcode and admits pairs only on CDNA5.
        static_assert(cdna5::Isa::WF_SIZE_MAX == 32 && !cdna5::Isa::MODE_HAS_GPR_IDX_EN);
        // Adding format-specific validation must also revisit this shortcut.
        static_assert(cdna5::Vds::validate_encoding().succeeded() &&
                      rdna4::Vds::validate_encoding().succeeded() &&
                      rdna3::Ds::validate_encoding().succeeded() &&
                      rdna3_5::Ds::validate_encoding().succeeded());
        // Check the three prefixes and the positions of all shared byte fields.
        constexpr auto layout = [](auto build, uint16_t narrow, uint16_t pair, uint16_t wide) {
          return std::array{build(narrow, {}), build(pair, {}), build(wide, {}),
                            build(wide, {.offset0 = 0x81,
                                         .offset1 = 0x82,
                                         .addr = 0x84,
                                         .data0 = 0x88,
                                         .data1 = 0x90,
                                         .vdst = 0xa0})};
        };
        constexpr auto ds = layout(cdna5::build_vds, cdna5::kDsLoadB32Vds, cdna5::kDsLoadB64Vds,
                                   cdna5::kDsLoadB128Vds);
        static_assert(ds == layout(rdna3::build_ds, rdna3::kDsLoadB32Ds, rdna3::kDsLoadB64Ds,
                                   rdna3::kDsLoadB128Ds));
        static_assert(ds == layout(rdna3_5::build_ds, rdna3_5::kDsLoadB32Ds, rdna3_5::kDsLoadB64Ds,
                                   rdna3_5::kDsLoadB128Ds));
        static_assert(ds == layout(rdna4::build_vds, rdna4::kDsLoadB32Vds, rdna4::kDsLoadB64Vds,
                                   rdna4::kDsLoadB128Vds));
        constexpr auto b32 = ds[0][0];
        static_assert(rdna3::build_ds(rdna3::kDsLoadB32Ds, {.gds = 1})[0] == (b32 | (1u << 17)) &&
                      rdna3_5::build_ds(rdna3_5::kDsLoadB32Ds, {.gds = 1})[0] ==
                          (b32 | (1u << 17)));
        constexpr auto vds = cdna5::build_vds(0)[0];
        constexpr auto vds_opcode = cdna5::build_vds(UINT8_MAX)[0] ^ vds;
        // GFX9 shifts the opcode down one bit and places ACC above it.
        // Match only ordinary VGPR loads. GDS and ACC require the full decoder.
        constexpr auto gfx9_opcode = cdna4::build_ds(UINT8_MAX)[0] ^ vds;
        static_assert(cdna4::build_ds(0)[0] == vds && (gfx9_opcode << 1) == vds_opcode);
        static_assert(cdna1::Ds::validate_encoding().succeeded() &&
                      cdna2::Ds::validate_encoding().succeeded() &&
                      cdna3::Ds::validate_encoding().succeeded() &&
                      cdna4::Ds::validate_encoding().succeeded());
        constexpr auto gfx9_ds =
            layout(cdna4::build_ds, cdna4::kDsReadB32Ds, cdna4::kDsReadB64Ds, cdna4::kDsReadB128Ds);
        static_assert(gfx9_ds == layout(cdna1::build_ds, cdna1::kDsReadB32Ds, cdna1::kDsReadB64Ds,
                                        cdna1::kDsReadB128Ds));
        static_assert(gfx9_ds == layout(cdna2::build_ds, cdna2::kDsReadB32Ds, cdna2::kDsReadB64Ds,
                                        cdna2::kDsReadB128Ds));
        static_assert(gfx9_ds == layout(cdna3::build_ds, cdna3::kDsReadB32Ds, cdna3::kDsReadB64Ds,
                                        cdna3::kDsReadB128Ds));
        static_assert([](auto encodings) {
          for (auto &code : encodings)
            code[0] = (code[0] & ~gfx9_opcode) | ((code[0] & gfx9_opcode) << 1);
          return encodings;
        }(gfx9_ds) == ds);
        const bool gfx9 = !cu.direct_gfx11_gfx12_encodings_;
        if ((prefix & ~(gfx9 ? gfx9_opcode : vds_opcode)) != vds || !cu.uses_registry_decoder_ ||
            (wf.mode_raw() & Wavefront::VSKIP_BIT) || wf.recording_issue() ||
            wf.exec() != wf.lane_mask() || wf.gpr_idx_en() || cu.config_.xcnt_checks_enabled() ||
            !cu.plugin_group_->empty() || cu.routed_memory_listener_ ||
            ScopedOperandDelegate::active()) {
          return false;
        }
        const std::array pair{encoding[0], encoding[1]};
        const auto code = std::bit_cast<cdna5::VdsMachineInst>(pair);
        const uint8_t opcode = gfx9 ? std::bit_cast<cdna4::DsMachineInst>(pair).op : code.op;
        if (code.data0 || code.data1 ||
            !cu.try_issue_dense_lds_load(wf, code.addr, code.vdst, opcode,
                                         static_cast<uint16_t>(encoding[0]))) {
          return false;
        }
        wf.clear_pending_alu_causes();
        wf.clear_setreg_vgpr_msb_hazard();
        cu.record_gws_instruction_progress(wf.process_id());
        wf.pc += sizeof(code);
        return true;
      }

      if (format == DirectFormat::Wmma) {
        constexpr auto f16 = cdna5::build_vop3p(cdna5::kVWmmaF3216x16x32F16Vop3p)[0];
        constexpr auto bf16 = cdna5::build_vop3p(cdna5::kVWmmaF3216x16x32Bf16Vop3p)[0];
        if (prefix == f16 || prefix == bf16) {
          return cu.try_issue_dense_cdna5_wmma(wf, std::array{encoding[0], encoding[1]});
        }
        // A scale32 prefix and a narrow mixed matrix occupy four words.
        constexpr auto scale = cdna5::build_vop3p(0x35)[0];
        constexpr auto mixed = cdna5::build_vop3p(cdna5::kVWmmaF3216x16x128F8f6f4Vop3p)[0];
        static_assert((scale >> 23) == (bf16 >> 23));
        return prefix == scale && (encoding[2] & 0xffff0000u) == mixed &&
               cu.try_issue_dense_cdna5_wmma(
                   wf, std::array{encoding[0], encoding[1], encoding[2], encoding[3]});
      }

      if (cu.observes_before_execute_instruction_ || cu.observes_after_execute_instruction_ ||
          cu.plugin_group_->observes_register_hazards() || ScopedOperandDelegate::active()) {
        return false;
      }
      DirectSopp op = DirectSopp::None;
      const auto integer = std::bit_cast<Sop2MachineInst>(encoding[0]);
      ScalarIntegerResult result;
      if (format == DirectFormat::Integer) {
        if (cu.observes_register_access_ || wf.in_trap_handler() ||
            !evaluate_scalar_integer(cu, wf, integer, encoding[1], result)) {
          return false;
        }
      } else {
        op = direct_sopp(prefix, cu.config_.arch);
        if (op == DirectSopp::None) {
          return false;
        }
      }
      wf.begin_instruction_execution();
      // Decoded scalar issue clears a stale after-execute request. Keep
      // the existing direct ALU hints' state handling unchanged.
      if (op != DirectSopp::AluHint) {
        wf.take_plugin_after_execute();
      }
      ++wf.trace_inst_count_;
      wf.note_potential_execution_effect();
      auto *scoreboard =
          cu.config_.memory_wait_checks_enabled() ? wf.memory_wait_scoreboard() : nullptr;
      if (scoreboard) {
        scoreboard->bind(wf.pc, &wf, &ComputeUnitCore::report_memory_wait);
      }
      wf.clear_pending_alu_causes();
      wf.clear_setreg_vgpr_msb_hazard();
      size_t count = 1;
      if (format == DirectFormat::Integer) {
        (void)RegisterAccess(wf).write_sgpr(wf.sgpr_alloc().base + integer.sdst, result.value);
        wf.write_scc(result.scc != 0);
        count += integer.ssrc0 == 255 || integer.ssrc1 == 255;
      } else if (op != DirectSopp::AluHint) {
        issue_gfx12_wait(wf, scoreboard, op, encoding[0]);
      }
      cu.record_gws_instruction_progress(wf.process_id());
      wf.pc += count * sizeof(encoding[0]);
      return true;
    };
    // A replaced decoder must see every instruction on both encoding families.
    if (!debugger_active && (direct_gfx11_gfx12_encodings_ ||
                             (uses_registry_decoder_ && arch_is_cdna_4_or_lower(config_.arch)))) {
      const auto &formats = direct_gfx11_gfx12_encodings_ ? kDirectFormats : kGfx9DirectFormats;
      const auto format = formats[words[0] >> 23];
      if (format != DirectFormat::None &&
          (format == DirectFormat::Sopp || format == DirectFormat::Lds ||
           config_.arch == IsaFamily::Cdna5) &&
          try_direct(*this, *active, words, format)) {
        return IssueOutcome::Issued;
      }
    }
  }

  const bool reuse_decoded = !debugger_active;
  auto &cache =
      snapshot && snapshot->compute_unit == this && snapshot->worker_cache && uses_registry_decoder_
          ? snapshot->worker_cache->cache
          : decoded_inst_cache_;
  DecodeResult decoded =
      cache.decode(*decoder_, active->pc, vmid, words, decode_error_.emitter(), reuse_decoded);
  if (decoded.failed()) [[unlikely]] {
    ++active->trace_inst_count_;
    drain_async_window();
    // Preserve debugger-first handling of illegal instructions. PM4 failures
    // remain exclusive to their submission and are handled below.
    const bool exception_claimed =
        !active->fail_pm4_submission() && illegal_inst_handler_ && illegal_inst_handler_(*active);
    // Only a debugger-owned stop can be repaired and resumed. Runtime ownership
    // covers notification delivery, not recovery of the simulator.
    if (exception_claimed && active->debug_halted()) {
      return IssueOutcome::NotIssued;
    }
    active->report_instruction_execution_error(InstructionExecutionError::DecodeFailure);
    const std::string failure = std::format(
        "CU {}: wf{} could not decode instruction at pc={:#x} (pid={} qid={} dispatch={} wg={}) "
        "words=[{:#x},{:#x},{:#x},{:#x}]: {}",
        this->name(), active->wf_id(), active->pc, active->process_id(), active->queue_id(),
        active->dispatch_id(), active->wg_id(), words[0], words[1], words[2], words[3],
        decode_error_.message());
    decode_error_({});
    handle_instruction_failure(*active, failure, exception_claimed);
    return IssueOutcome::NotIssued;
  }
  Instruction *const inst = decoded.value().get();
  const uint64_t instruction_pc = active->pc;
  // Avoid building a closure of references to the decode key on every issue.
  const auto finish_issue = [&](IssueOutcome outcome) __attribute__((always_inline)) {
    if (reuse_decoded) {
      cache.return_completed(instruction_pc, vmid, words, decoded);
    }
    return outcome;
  };
  // Only pipeline transfers can consume the decoded object before the failure
  // check. Save its mnemonic at those transfers and read it lazily otherwise.
  const auto fail_current_instruction = [&](std::string_view transferred_mnemonic = {}) {
    const auto instruction_mnemonic =
        decoded.succeeded() ? decoded.value()->mnemonic() : transferred_mnemonic;
    // A completion observer can reject the tensor's first attempt before the
    // outcome branch below. Other callers may have transferred the instruction
    // to a pipeline already, so inspect only the still-owned decoded object.
    if (decoded.succeeded() && is_tensor_dma_instruction(*decoded.value())) {
      tensor_dma_pipeline_.record_initial_outcome(*decoded.value(), *active,
                                                  MemoryPipelineStatistics::Terminal::Failed);
    }
    if constexpr (EnableAsync) {
      if (window) {
        window->drain();
      }
    }
    if (active->instruction_execution_error_detail()) {
      execution_failure_detail_ = active->instruction_execution_error_detail();
    }
    active->pc = instruction_pc;
    const std::string_view preserved_mnemonic = active->instruction_execution_error_mnemonic();
    fail_wave_instruction(*active,
                          preserved_mnemonic.empty() ? instruction_mnemonic : preserved_mnemonic,
                          instruction_pc, active->instruction_execution_error(),
                          // Taken before reporting, so a throwing failure handler
                          // cannot leave it for the next instruction.
                          std::exchange(execution_failure_detail_, {}));
  };
  // Operand resolution outside execute_instruction() participates in the same
  // per-instruction failure contract as the generated execution callback.
  active->begin_instruction_execution();
  // A failed issue can leave an after-execute request that was never delivered.
  active->take_plugin_after_execute();

  const bool gfx10 =
      config_.arch == rocjitsu::IsaFamily::Rdna1 || config_.arch == rocjitsu::IsaFamily::Rdna2;
  // Generated decodes carry the operation. A synthetic decoder can still
  // identify the code-end marker by name.
  const auto operation = inst->amdgpu_operation();
  const bool code_end =
      (operation == Operation::S_CODE_END ||
       (operation == Operation::Unknown && inst->mnemonic() == "s_code_end")) &&
      (gfx10 || config_.arch == rocjitsu::IsaFamily::Rdna3 ||
       config_.arch == rocjitsu::IsaFamily::Rdna3_5 || config_.arch == rocjitsu::IsaFamily::Rdna4 ||
       config_.arch == rocjitsu::IsaFamily::Cdna5);
  const bool software_trap = inst->flags() & SOFTWARE_TRAP;
  const auto trap_config =
      (code_end || software_trap) && !active->in_trap_handler() && trap_handler_resolver_
          ? trap_handler_resolver_(*active)
          : std::nullopt;
  const bool enters_trap = trap_config && trap_config->tba != 0;
  const bool ordered_end = gfx10 && inst->mnemonic() == "s_endpgm_ordered_ps_done";
  if (enters_trap || code_end || ordered_end) [[unlikely]] {
    // Drain older requests before publishing the trap or ordered pixel completion.
    drain_async_window();
    active->set_wait_all();
    if (!active->wait_satisfied()) {
      return finish_issue(IssueOutcome::NotIssued);
    }
  }
  ++active->trace_inst_count_;

  int inst_size_signed = inst->size();
  assert(inst_size_signed > 0 && "instruction size must be positive");
  const auto inst_size = static_cast<uint64_t>(inst_size_signed);
  if constexpr (Record) {
    record->words = words;
    record->word_count = static_cast<uint32_t>(inst_size / sizeof(words[0]));
    assert(record->word_count <= record->words.size());
  }
  // Skipped vector instructions never issue: no register/plugin effects, wait
  // counter changes, or async matrix submission. Scalar instructions still run.
  if ((active->mode_raw() & Wavefront::VSKIP_BIT) && inst->is_vskip_affected()) {
    active->pc += inst_size;
    return finish_issue(IssueOutcome::NotIssued);
  }
  if (gfx10 && !can_issue_clause_member(*active, *inst, words[0])) {
    --active->trace_inst_count_;
    return finish_issue(IssueOutcome::NotIssued);
  }
  // S_WAIT_EVENT defers debugger single-step until the export grant.
  if (active->debug_single_step() && has_typed_export_waits(config_.arch) &&
      inst->mnemonic() == "s_wait_event" && active->waits_for_export_grant(words[0])) {
    active->set_state(WfState::EXPORT_WAIT);
    --active->trace_inst_count_;
    return finish_issue(IssueOutcome::NotIssued);
  }
  // A held export has not issued or consumed its source registers. Recheck
  // its decoded target and DONE/EXEC rules after the frontend grants storage.
  if (inst->is_memory_wait_producer() && has_typed_export_waits(config_.arch) &&
      !active->export_ready()) {
    RegisterModifiers modifiers;
    inst->amdgpu_register_modifiers(modifiers);
    if (modifiers.shader_export &&
        active->shader_export_issue(*modifiers.shader_export) == ShaderExportIssue::WaitForReady) {
      active->set_state(WfState::EXPORT_WAIT);
      --active->trace_inst_count_;
      return finish_issue(IssueOutcome::NotIssued);
    }
  }
  // Pixel parameters become available when the graphics stage sets LDS_PARAM_RDY.
  // Park before recording an issue or reading M0 so the load can retry cleanly.
  if ((config_.arch == rocjitsu::IsaFamily::Rdna3 ||
       config_.arch == rocjitsu::IsaFamily::Rdna3_5) &&
      !active->parameters_ready() && active->exec() != 0 &&
      (inst->mnemonic() == "lds_direct_load" || inst->mnemonic() == "lds_param_load")) {
    active->set_state(WfState::PARAM_WAIT);
    --active->trace_inst_count_;
    return finish_issue(IssueOutcome::NotIssued);
  }
  // VINTERP consumes its operands only after WAIT_EXP is satisfied. Park on
  // the instruction itself so a late LDS parameter return is visible on retry.
  if (inst->has_embedded_memory_wait() &&
      (config_.arch == rocjitsu::IsaFamily::Rdna3 ||
       config_.arch == rocjitsu::IsaFamily::Rdna3_5) &&
      active->wait_counters().expcnt) {
    const auto threshold = waitcheck_detail::WaitcheckTarget::vinterp_wait_exp(*inst);
    if (threshold && active->wait_counters().expcnt > *threshold) {
      active->wait_for({.expcnt = static_cast<uint8_t>(*threshold)});
      --active->trace_inst_count_;
      return finish_issue(IssueOutcome::NotIssued);
    }
  }

  // A decoded instruction may publish memory through a cache, a translated
  // access, or an async pipeline. NOP and ENDPGM create no new memory effect;
  // all other instructions conservatively block completion rebinding.
  if (active->needs_execution_effect_mark() && inst->mnemonic() != "s_nop" &&
      inst->mnemonic() != "s_endpgm") {
    active->note_potential_execution_effect();
  }
  const bool wait_checks_enabled = config_.memory_wait_checks_enabled();
  auto *wait_state = wait_checks_enabled ? active->memory_wait_scoreboard() : nullptr;
  if (wait_state) {
    // GFX10 split waits retire dependencies after the SGPR read, once their true
    // modulo threshold is available. The read itself can have a dependency.
    if (!inst->is_waitcnt() &&
        (inst->has_embedded_memory_wait() ||
         (inst->is_memory_wait_producer() && wait_state->may_need_backpressure()) ||
         (config_.arch == rocjitsu::IsaFamily::Cdna5 &&
          wait_state->outstanding(WaitCounterKind::X) &&
          waitcheck_detail::WaitcheckTarget::is_xcnt_drain(*inst)))) {
      wait_state->before(*inst, config_.arch, active->exec());
    }
    bind_memory_wait(*wait_state, *inst, *active);
  }
  const bool deferred_texel_feedback =
      wait_checks_enabled && (inst->flags() & CONDITIONAL_LAST_VGPR_DEF);
  const bool check_prepared_memory =
      deferred_texel_feedback ||
      (inst->is_memory_wait_producer() && !(inst->flags() & SIMPLE_MEMORY_RESULT) && wait_state &&
       !wait_state->empty() &&
       MemoryWaitScoreboard::needs_prepared_payload_lanes(*inst, config_.arch));
  bool wait_checked = false;

  if constexpr (EnableAsync) {
    bool may_submit = true;
    std::optional<uint64_t> issuer;
    auto *admission = storage ? storage->admission : nullptr;
    if (window && window->take_issuer(fetch_pc)) {
      may_submit = false;
      if (admission) {
        ++admission->stats.issuer;
      }
    } else if (admission && matrix_coexecution::async_candidate(*inst)) {
      // Capacity can become available between this check and submit_mma().
      // Skipping lookahead must keep this instruction inline in that case.
      may_submit = false;
      if (async_pool().available()) {
        MmaAdmissionCache::Words first;
        std::ranges::copy_n(words.begin(), first.size(), first.begin());
        issuer = admission->inspect(*decoder_, inst_cache_, *memory_, vm_access, fetch_pc, vmid,
                                    active->num_vgprs(), storage->has_accvgprs, first);
        may_submit = issuer.has_value();
      }
    }
    if (may_submit && !window && storage && matrix_coexecution::async_candidate(*inst) &&
        async_pool().available()) {
      window = &storage->window.emplace(*this, *active, storage->has_accvgprs);
    }
    if (window) {
      window->before(*inst);
      if (active->is_halted()) {
        return finish_issue(IssueOutcome::NotIssued);
      }
      if (wait_state && !check_prepared_memory) {
        wait_state->check_instruction(*inst, *active);
        if (active->instruction_execution_failed()) [[unlikely]] {
          fail_current_instruction();
          return IssueOutcome::Issued;
        }
        wait_checked = true;
      }
      const auto submitted_mnemonic = inst->mnemonic();
      const bool submitted = may_submit && window->submit_mma(decoded.value());
      if (submitted) {
        check_static_isa_diagnostics(*inst, *active);
        if (issuer) {
          window->reserve_issuer(*issuer);
        }
        // Async execution bypasses execute_instruction(), but the submitted
        // instruction still ends the immediately-adjacent setreg hazard.
        active->clear_setreg_vgpr_msb_hazard();
        if (observes_async_instruction_issued_) {
          plugin_group_->onAmdgpuAsyncInstructionIssued(active->pc, *inst, *active);
        }
        if (active->instruction_execution_failed()) [[unlikely]] {
          fail_current_instruction(submitted_mnemonic);
          return IssueOutcome::Issued;
        }
        active->pc += inst_size;
        record_gws_instruction_progress(active->process_id());
        return finish_issue(IssueOutcome::Issued);
      }
    }
  }

  bool gfx10_sopk_wait = false;
  if (wait_state) {
    if (!wait_checked && !check_prepared_memory) {
      if (!wait_state->empty()) {
        wait_state->check_instruction(*inst, *active);
      }
      if (active->instruction_execution_failed()) [[unlikely]] {
        fail_current_instruction();
        return IssueOutcome::Issued;
      }
    }
    // An explicit wait reads its threshold operands before it can retire producers.
    if (inst->is_waitcnt()) {
      gfx10_sopk_wait = gfx10 && WaitCounterPolicy::is_gfx10_sopk_wait(*inst, config_.arch);
      if (!gfx10_sopk_wait) {
        wait_state->before(*inst, config_.arch, active->exec());
      }
    }
  }

  struct ProbeWaitIssue {
    MemoryWaitScoreboard::IssueSnapshot before;
    uint64_t pc;
    uint64_t wave_generation;
  };
  std::optional<ProbeWaitIssue> probe_wait_issue;
  uint64_t deferred_gds_sources = 0;
  if (inst->is_memory_wait_producer() && wait_checks_enabled) {
    if (debugger_active) {
      probe_wait_issue = ProbeWaitIssue{active->ensure_memory_wait_scoreboard().issue_snapshot(),
                                        active->pc, active->dispatch_generation()};
    }
    if (!check_prepared_memory) {
      track_memory_wait(*inst, *active, &deferred_gds_sources);
      if (active->instruction_execution_failed()) [[unlikely]] {
        fail_current_instruction();
        return IssueOutcome::Issued;
      }
    }
  }

  // The cause classifiers report into this as they run; see alu_exceptions.h.
  active->clear_pending_alu_causes();

  if constexpr (util::Logger::group_enabled(util::Logger::GROUP_VM)) {
    if (active->num_vgprs_ > 0) {
      util::Logger::vm([&](auto &os) {
        uint32_t vb = active->vgpr_alloc().base;
        os << std::format("{} wg[{}] wf[{}] EXECUTE #{} pc={:#x} {} sz={}", full_path(),
                          active->wg_id(), active->wf_id(), active->trace_inst_count_, active->pc,
                          inst->mnemonic(), inst_size);
        os << " enc=";
        for (uint64_t w = 0; w < inst_size / 4; ++w) {
          os << std::format("{}{:08x}", w ? "," : "", words[w]);
        }
        os << std::format(" scc={} vcc={:x} exec={:x}", active->read_scc(), active->vcc(),
                          active->exec());
        uint32_t nvr = std::min(active->num_vgprs_, 16u);
        for (uint32_t ln = 0; ln < active->wf_size_; ++ln) {
          os << std::format("\n[rj log VM]  PRE L{}: v[0:{}]=", ln, nvr - 1);
          for (uint32_t r = 0; r < nvr; ++r) {
            os << std::format("{}{:x}", r ? "," : "", read_vgpr(vb + r, ln));
          }
        }
      });
    }
  }

  const auto observe_before_execute = [&]() __attribute__((always_inline)) {
    if (observes_before_execute_instruction_) [[unlikely]] {
      plugin_group_->onAmdgpuBeforeExecuteInstruction(
          active->pc, *inst, *active,
          std::span(words).first(std::max<size_t>(kFirstFetchWords, inst_size / 4)));
    }
    if (active->instruction_execution_failed()) [[unlikely]] {
      fail_current_instruction();
      return false;
    }
    return true;
  };

  // s_trap enters the per-process handler configured by SET_TRAP_HANDLER. The
  // hardware saves the interrupted PC/status in TTMPs and begins fetching at
  // TBA. The handler advances TTMP0:1 for software traps, sends the KFD
  // interrupt message, restores STATUS, and returns through s_rfe_b64.
  if (code_end || software_trap) [[unlikely]] {
    if (code_end) {
      active->set_trapsts(active->trapsts() | (1u << 11)); // EXCP_FLAG_PRIV.ILLEGAL_INST
    }
    // A trap stalled on older memory has not issued yet. Deliver the before
    // hook and end the setreg hazard slot only when the instruction proceeds.
    const auto begin_trap = [&] {
      if (!observe_before_execute()) {
        return false;
      }
      active->clear_setreg_vgpr_msb_hazard();
      return true;
    };
    const uint32_t trap_id =
        code_end ? 0u : words[0] & (active->uses_separate_trap_ctrl() ? 0xFu : 0xFFu);
    if (enters_trap) {
      if (!begin_trap()) {
        return IssueOutcome::Issued;
      }
      retire_trap_entry_waits(*active);
      if (active->instruction_execution_failed()) [[unlikely]] {
        fail_current_instruction();
        return IssueOutcome::Issued;
      }
      const auto saved_pc = active->pc;
      enter_trap_handler(*active, *trap_config, trap_id, saved_pc);
      if (active->instruction_execution_failed()) [[unlikely]] {
        fail_current_instruction();
        return IssueOutcome::Issued;
      }
      if (software_trap && observes_after_execute_instruction_) {
        plugin_group_->onAmdgpuAfterExecuteInstruction(saved_pc, *inst, *active);
      }
      if (active->instruction_execution_failed()) [[unlikely]] {
        fail_current_instruction();
        return IssueOutcome::Issued;
      }
      return finish_issue(IssueOutcome::Issued);
    }
    if (!begin_trap()) {
      return IssueOutcome::Issued;
    }
    if (code_end) {
      const bool delivered =
          !active->fail_pm4_submission() && illegal_inst_handler_ && illegal_inst_handler_(*active);
      if (delivered && active->debug_halted()) {
        return finish_issue(IssueOutcome::NotIssued);
      }
      active->set_status_raw(active->status_raw() | Wavefront::kStatusFatalHaltMask);
      active->report_instruction_execution_error(InstructionExecutionError::IllegalInstruction);
      handle_instruction_failure(*active, "s_code_end issued", delivered);
      return IssueOutcome::NotIssued;
    }
    active->pc += inst_size;
    return finish_issue(IssueOutcome::Issued);
  }

  if (!observe_before_execute()) {
    return IssueOutcome::Issued;
  }

  if (!gfx10 && (inst->flags() & (INDIRECT_BRANCH | INDIRECT_CALL))) {
    if (operation == Operation::S_SETPC_B64 || operation == Operation::S_SWAPPC_B64 ||
        operation == Operation::S_SET_PC_I64 || operation == Operation::S_SWAP_PC_I64) {
      const Operand *target_operand = inst->src_operand(0);
      assert(target_operand && "indirect PC instruction must have a target operand");
      uint64_t target = RegisterAccess(*active).read_scalar64(*target_operand);
      if (active->instruction_execution_failed()) [[unlikely]] {
        fail_current_instruction();
        return IssueOutcome::Issued;
      }
      if (target == 0) {
        // The null-PC return sentinel terminates like s_endpgm, including its
        // implicit memory wait before registers and the wave slot are freed.
        active->end();
        return finish_issue(IssueOutcome::Issued);
      }
    }
  }

  // Sampled before execute so the trap-return test below can be a state
  // transition rather than a per-ISA mnemonic list. See its use.
  const bool was_in_trap_handler = active->in_trap_handler();

  // Keep synchronous memory scratch local to the CU. A pipeline that keeps
  // the instruction also keeps its state, leaving the slot empty.
  const auto memory_storage = [&]() -> Instruction::RetiredStorage & {
    return inst->amdgpu_memory_addressing() == MemoryAddressing::Scalar ? scalar_memory_storage_
                                                                        : vector_memory_storage_;
  };
  // Tensor DMA is a wait producer and executes before memory pipeline issue.
  if (reuse_decoded && (inst->is_memory_op() || inst->is_memory_wait_producer())) {
    if (inst->amdgpu_memory_addressing() == MemoryAddressing::Tensor) {
      tensor_memory_storage_.offer(*inst);
    } else if (inst->is_memory_op()) {
      memory_storage().offer(*inst);
    }
  }
  const uint32_t executing_process = active->process_id();
  const util::Result execution_result =
      execute_instruction_locked(inst, *active, &execution_failure_detail_);
  if (execution_result.succeeded() && check_prepared_memory) {
    if (wait_state) {
      wait_state->check_instruction(*inst, *active);
    }
    if (!active->instruction_execution_failed()) {
      track_memory_wait(*inst, *active, &deferred_gds_sources);
    }
  }

  if (execution_result.failed() || active->instruction_execution_failed()) [[unlikely]] {
    // GWS rejection already cancels the dispatch and publishes its failure.
    // Its retained error belongs to the halted slot, whose identity was reset.
    if (active->is_halted()) {
      execution_failure_detail_.clear();
    } else {
      fail_current_instruction();
    }
    return IssueOutcome::Issued;
  }

  if (gfx10_sopk_wait) {
    wait_state->wait(active->wait_target().gfx10_wait_fields());
  }

  record_gws_instruction_progress(executing_process);

  // A terminating instruction (s_endpgm with no pending waits) halts the wave
  // inside execute_instruction, which frees and resets its slot. Its registers,
  // pc, and allocations are now zeroed, so the after-execute hook, result logging,
  // and pc-advance below must not run on the dead slot. The dedicated
  // onAmdgpuWavefrontHalted hook already fired (with live state) from halt().
  // The completed s_endpgm can return to the decoded cache on scope exit.
  //
  // Note the intentional asymmetry: an s_endpgm that defers to ENDING (pending
  // memory waits) is NOT halted here, so it DOES fire onAmdgpuAfterExecuteInstruction
  // below; the immediate-halt case does not. onAmdgpuWavefrontHalted is the
  // authoritative terminal hook and fires in both cases — consumers should observe
  // termination there, not via the after-execute hook.
  if (active->is_halted()) {
    return finish_issue(IssueOutcome::Issued);
  }

  if (wait_state && checks_gds_source_lifetime(config_.arch) && !inst->is_memory_wait_producer()) {
    if (auto reg = active->instruction_exec_write()) {
      wait_state->access(*reg, ~uint64_t{0}, MemoryWaitScoreboard::kFullDwordByteMask, true);
      if (active->instruction_execution_failed()) [[unlikely]] {
        fail_current_instruction();
        return IssueOutcome::Issued;
      }
    }
  }

  if (observes_after_execute_instruction_ &&
      (ExecutionPluginGroup::matches_after_execute_flags(inst->flags(),
                                                         after_execute_instruction_flags_) ||
       active->plugin_after_execute_requested())) [[unlikely]] {
    plugin_group_->onAmdgpuAfterExecuteInstruction(active->pc, *inst, *active);
  }
  if (active->instruction_execution_failed()) [[unlikely]] {
    fail_current_instruction();
    return IssueOutcome::Issued;
  }

  if constexpr (util::Logger::group_enabled(util::Logger::GROUP_VM)) {
    if (active->num_vgprs_ > 0) {
      util::Logger::vm([&](auto &os) {
        uint32_t vb = active->vgpr_alloc().base;
        os << std::format("RESULT #{} scc={} vcc={:x} exec={:x}", active->trace_inst_count_,
                          active->read_scc(), active->vcc(), active->exec());
        uint32_t nvr = std::min(active->num_vgprs_, 16u);
        for (uint32_t ln = 0; ln < active->wf_size_; ++ln) {
          os << std::format("\n[rj log VM]  POST L{}: v[0:{}]=", ln, nvr - 1);
          for (uint32_t r = 0; r < nvr; ++r) {
            os << std::format("{}{:x}", r ? "," : "", read_vgpr(vb + r, ln));
          }
        }
      });
    }
  }

  if (is_tensor_dma_instruction(*inst)) {
    const VmAccessOutcome tensor_outcome = tensor_dma_outcome(*inst);
    if constexpr (Record) {
      if (tensor_outcome == VmAccessOutcome::Complete ||
          tensor_outcome == VmAccessOutcome::Unavailable)
        record->charges.types[record->charges.size++] = WaitCounterType::TENSORCNT;
    }
    if (tensor_outcome == VmAccessOutcome::Unavailable) {
      tensor_dma_pipeline_.defer_unavailable(decoded.value().release(), *active);
      active->pc += inst_size;
      return IssueOutcome::Issued;
    }
    tensor_dma_pipeline_.record_initial_outcome(*inst, *active,
                                                tensor_outcome == VmAccessOutcome::Complete
                                                    ? MemoryPipelineStatistics::Terminal::Completed
                                                    : MemoryPipelineStatistics::Terminal::Failed);
    if (tensor_outcome != VmAccessOutcome::Complete) {
      drain_async_window();
      util::Logger::vm("CU ", this->name(), ": wf", active->wf_id(),
                       " HALT(TensorDmaVmAccess) pc=0x", std::hex, active->pc, std::dec,
                       " vmid=", vmid, " outcome=", static_cast<unsigned>(tensor_outcome));
      const uint64_t issue_pc = active->pc;
      active->pc += inst_size;
      handle_memory_access_failure(*active, tensor_outcome, issue_pc);
      return IssueOutcome::Issued;
    }
    if (reuse_decoded) {
      inst->retire_data();
      tensor_memory_storage_.collect(*inst);
    }
    active->pc += inst_size;
    return finish_issue(IssueOutcome::Issued);
  }

  // Wait producers outside the pipelines complete inline. Record the
  // same units the instruction model reserves, excluding a single-wave
  // RDNA4 barrier signal that has no workgroup barrier to signal.
  if constexpr (Record) {
    if (!inst->is_memory_op() && inst->is_memory_wait_producer() &&
        !(config_.arch == rocjitsu::IsaFamily::Rdna4 &&
          inst->amdgpu_operation() == Operation::S_BARRIER_SIGNAL_ISFIRST &&
          !active->cu().in_multiwave_workgroup())) {
      record->charges = InstructionTiming::issue_counters(*inst, config_.arch);
    }
  }

  // Ordinary non-memory instructions have no memory probe or fault to
  // process. Keep trap returns and new ALU causes on the delivery path.
  if (!inst->is_memory_op() && !was_in_trap_handler &&
      !(active->pending_alu_causes() & kAluExceptionTrapstsMask)) [[likely]] {
    active->pc += inst_size;
    return finish_issue(IssueOutcome::Issued);
  }

  // Capture debugger probe info before the pipeline consumes the instruction.
  // The checks run after the PC advances (below) so that a wave stopped on a
  // watchpoint or memory fault resumes past the access instead of re-executing
  // it. Gated on debug_active_ so non-debugged runs pay no per-access cost.
  // ATC hints can warm a cache line without issuing a shader data read or write.
  const bool debug_probe =
      debugger_active && inst->is_memory_op() && inst->data() &&
      (inst->data()->tag() == GLOBAL_MEM ||
       (inst->data()->tag() == SCALAR_MEM && !inst->data_as<ScalarMemState>()->translation_probe));
  struct DebugMemoryRange : MemoryByteRange {
    bool shared;
  };
  std::vector<DebugMemoryRange> debug_ranges;
  bool dbg_is_write = false;
  bool dbg_is_atomic = false;
  if (debug_probe) [[unlikely]] {
    const uint64_t shared_base =
        active->use_wave_apertures() ? active->shared_aperture_base() : shared_aperture_base_;
    const uint64_t shared_limit =
        active->use_wave_apertures() ? active->shared_aperture_limit() : shared_aperture_limit_;
    const auto add_range = [&](MemoryByteRange range,
                               std::optional<bool> flat_shared = std::nullopt) {
      debug_ranges.push_back({range, flat_shared.value_or(flat_in_shared_aperture(
                                         range.address, shared_base, shared_limit))});
    };
    if (inst->data()->tag() == SCALAR_MEM) {
      auto &d = *inst->data_as<ScalarMemState>();
      dbg_is_atomic = d.atomic_op != AtomicOp::NONE;
      dbg_is_write = !d.is_load || dbg_is_atomic;
      if (!d.memviol && d.load_dword_mask) {
        if (!dbg_is_atomic && d.elem_size >= sizeof(uint32_t) && d.load_dword_mask != 0xffff) {
          for (uint32_t i = 0; i < d.num_dwords; ++i) {
            if (d.load_dword_mask & (1u << i)) {
              add_range({d.addr + i * sizeof(uint32_t), sizeof(uint32_t)});
            }
          }
        } else {
          add_range(
              {d.addr, std::max(1u, dbg_is_atomic ? d.elem_size : d.num_dwords * d.elem_size)});
        }
      }
    } else {
      auto &d = *inst->data_as<VectorMemState>();
      dbg_is_atomic = (d.atomic_op != AtomicOp::NONE);
      dbg_is_write = !d.is_load || dbg_is_atomic;
      // std::max on both arms: VectorMemState::elem_size defaults to 0 and the
      // range check below reports a zero-sized range as *unmapped*, so an
      // atomic whose decoder left elem_size unset would fault on every lane of
      // a perfectly mapped buffer.
      const uint32_t bytes = std::max(1u, dbg_is_atomic ? d.elem_size : d.num_elems * d.elem_size);
      // The debugger and the issued transfer must agree even if a callback
      // republishes the sparse ranges or replaces the address-space root.
      const bool check_residency = d.check_texel_residency && active->address_space() &&
                                   vm_access && vm_access->info().ready;
      const bool check_buffer = d.reports_buffer_residency() && active->address_space() &&
                                vm_access && vm_access->info().ready;
      const auto ranges = check_residency ? vm_access->nonresident_prt_ranges() : nullptr;
      const bool check_feedback =
          d.image_status && active->address_space() && vm_access && vm_access->info().ready;
      if (check_residency || check_feedback || check_buffer) {
        d.translated.access = *vm_access;
        d.translated.initialized = true;
      }
      // Check sparse textures before offering a fault or watchpoint. The pipeline
      // reuses both the snapshot and the per-tap decisions made for the debugger.
      const bool feedback_ready =
          !check_feedback || qualify_image_feedback(d, *vm_access) == VmAccessOutcome::Complete;
      if (check_buffer) {
        qualify_buffer_residency(d, *vm_access);
      }
      const auto &element_lanes = d.element_lane_masks;
      debug_ranges.reserve(d.wf_size);
      const bool flat = inst->mnemonic().starts_with("flat_");
      auto record = [&](uint64_t lanes, std::span<const uint64_t> addresses,
                        TranslatedMemoryProgress *progress) {
        if (!feedback_ready || d.rejects_private_atomic(lanes)) {
          return;
        }
        if (check_residency) {
          const auto missing = nonresident_texel_lanes(d, addresses, lanes, ranges.get());
          if (progress) {
            progress->nonresident_lanes = missing;
          }
          lanes &= ~missing;
        }
        while (lanes) {
          const auto lane = std::countr_zero(lanes);
          lanes &= lanes - 1;
          std::optional<bool> flat_shared;
          if (flat) {
            const uint64_t pointer =
                d.per_lane_addr[lane] -
                (flat_selects_segment_before_offset(arch()) ? d.flat_aperture_offset : 0);
            flat_shared = !(d.scratch_lane_mask & (uint64_t{1} << lane)) &&
                          flat_in_shared_aperture(pointer, shared_base, shared_limit);
            if (*flat_shared) {
              const uint64_t offset = d.per_lane_addr[lane] - shared_base;
              if (flat_offset_is_dds(arch(), offset) ||
                  flat_shared_atomic_misaligned(arch(), d, offset)) {
                debug_ranges.clear();
                return;
              }
            }
          }
          if (d.scratch_swizzle || !element_lanes.empty()) {
            any_texel_byte_range(d, lane, addresses[lane], element_lanes,
                                 [&](MemoryByteRange range) {
                                   add_range(range, flat_shared);
                                   return false;
                                 });
          } else {
            add_range({addresses[lane], bytes}, flat_shared);
          }
        }
      };
      const uint64_t lanes =
          transpose_request_lane_mask(d, active->wf_size()) & active->lane_mask();
      if (!visit_image_sample_taps(d, [&](auto &tap) {
            const uint64_t resident = tap.lane_mask & lanes & ~image_tap_misses(tap);
            if constexpr (requires { tap.translated; }) {
              record(resident, tap.addresses, &tap.translated);
            } else {
              record(resident, tap.addresses, nullptr);
            }
          })) {
        record(d.image_status ? lanes & ~d.image_status->misses : lanes, d.per_lane_addr,
               &d.translated);
      }
    }
  }
  // One predicate for the whole access, used both to decide that this
  // instruction faulted and to pick the address reported to the debugger below.
  // The two must agree: if the decision said "faulted" and the report loop then
  // found no faulting address, the access would be dropped with nothing
  // delivered. Checking only the first byte let a multi-byte load, store or
  // atomic that starts near the end of a mapped page run off it unnoticed, so
  // each actual byte range is validated.
  const uint32_t dbg_vmid = active->process_id();
  auto access_faults = [&](const DebugMemoryRange &range) {
    const uint64_t addr = range.address;
    if (range.shared) {
      return false;
    }
    if (vm_address_space) {
      const VmAccessKind access = dbg_is_atomic  ? VmAccessKind::Atomic
                                  : dbg_is_write ? VmAccessKind::Write
                                                 : VmAccessKind::Read;
      return vm_access->query_access(addr, range.bytes, access) == VmAccessOutcome::Faulted;
    }
    return dbg_vmid != 0;
  };
  // Locate the faulting address once. The report loop below resumes from this
  // iterator rather than rescanning: each access_faults() call is a page-table
  // walk per touched page.
  auto first_fault = debug_ranges.end();
  if (debug_probe && memory_violation_handler_) {
    first_fault = std::ranges::find_if(debug_ranges, access_faults);
  }
  const bool debug_memory_fault = first_fault != debug_ranges.end();

  // The trap return is whatever instruction just left the handler. Asking the
  // wave rather than matching mnemonics keeps this ISA-agnostic: the spelling
  // differs per ISA (gfx1250 uses s_rfe_i64), and a hard-coded list silently
  // stops calling notify_trap_complete() for any spelling it misses -- KFD is
  // never told the handler returned and the debugger hangs. Only the generated
  // s_rfe body clears the flag.
  const bool trap_return = was_in_trap_handler && !active->in_trap_handler();

  // A frontend may claim an architectural fault for either a debugger or a
  // runtime exception owner. The probe is CU-wide, so an attached debugger
  // also enables it for other processes. Only Faulted queries are offered:
  // transient translation failures, revoked snapshots and invalid requests
  // remain on the typed memory pipeline's retry/cancellation path.
  //
  // Report against the resume PC. The frontend can restore the issue PC for
  // XNACK; if it declines, undo only our advance before routing the instruction
  // normally. A declining handler may itself have changed the PC.
  const uint64_t issue_pc = active->pc;
  bool fault_claimed = false;
  if (debug_memory_fault && !active->debug_halted()) [[unlikely]] {
    active->pc += inst_size;
    // first_fault is already known to fault, so it is reported without a second
    // range walk; only the lanes after it still have to be tested.
    for (auto it = first_fault; it != debug_ranges.end(); ++it) {
      if ((it == first_fault || access_faults(*it)) &&
          memory_violation_handler_(*active, it->address, dbg_is_write, issue_pc)) {
        fault_claimed = true;
        break;
      }
    }
    // Only undo our own advance. A declining handler is still free to have
    // moved the wave (entering a trap handler, for instance); clobbering that
    // would resume the application with the handler's state half-installed.
    if (!fault_claimed && active->pc == issue_pc + inst_size) {
      active->pc = issue_pc;
    }
  }

  if (fault_claimed) {
    if (probe_wait_issue && active->dispatch_generation() == probe_wait_issue->wave_generation) {
      // The probe bypassed pipeline issue. Cancel exactly the positions tracked
      // before execution, including X and the selected FLAT domains, even when
      // the claimant changed MODE or registers. A reset wave already cleared them.
      [[maybe_unused]] const bool cancelled = active->memory_wait_scoreboard()->cancel_last_issue(
          probe_wait_issue->pc, probe_wait_issue->before);
      assert(cancelled && "Claimed memory probe has no matching wait-check issue");
    }
    return finish_issue(IssueOutcome::Issued);
  }
  if (inst->is_memory_op()) {
    if (!inst->data()) {
      if (reuse_decoded) {
        memory_storage().collect(*inst);
      }
      // A memory execute path can intentionally reject an invalid complete
      // register operand before constructing pipeline state. Treat that as a
      // fully suppressed instruction: no route callback, wait-counter update,
      // or memory transaction is permitted. Retain the decode for reuse,
      // including warm LDS-direct entries whose EXEC mask is zero and whose
      // prior dynamic state is retired.
      if (deferred_gds_sources) {
        lock_gds_sources(*inst, *active, deferred_gds_sources);
      }
    } else {
      if (inst->data()->tag() == GLOBAL_MEM) {
        auto *d = inst->data_as<VectorMemState>();
        if (wait_state && has_gfx11_plus_image_operands(config_.arch) &&
            d->image_store_component_mask && d->atomic_op == AtomicOp::NONE && d->lane_mask) {
          wait_state->check_image_store_payload(*inst, *active);
        }
        d->issue_pc = active->pc;
      }
      const auto routed_mnemonic = inst->mnemonic();
      const VmAccessOutcome memory_outcome = route_prepared_memory_inst<Record>(
          decoded.value(), *active, deferred_gds_sources, record);
      if (active->instruction_execution_failed()) [[unlikely]] {
        fail_current_instruction(routed_mnemonic);
        return IssueOutcome::Issued;
      }
      if (memory_outcome != VmAccessOutcome::Complete) {
        if (memory_outcome == VmAccessOutcome::Unavailable) {
          request_functional_yield();
          return finish_issue(IssueOutcome::Issued);
        }
        // Ordinary memory instructions may overlap independent matrix work.
        // Join that work before a terminal fault releases the wave's registers.
        drain_async_window();
        util::Logger::vm("CU ", this->name(), ": wf", active->wf_id(), " HALT(DataVmAccess) pc=0x",
                         std::hex, active->pc, std::dec, " vmid=", vmid,
                         " outcome=", static_cast<unsigned>(memory_outcome));
        active->pc += inst_size;
        handle_memory_access_failure(*active, memory_outcome, issue_pc);
        return IssueOutcome::Issued;
      }
      if (decoded.succeeded()) {
        decoded.value()->retire_data();
        if (reuse_decoded) {
          memory_storage().collect(*inst);
        }
      }
      if (active->state() == WfState::MEMORY_TRAP) {
        active->pc += inst_size;
        deliver_memory_trap(*active);
        return finish_issue(IssueOutcome::Issued);
      }
    }
  }

  active->pc += inst_size;

  // Deliver on the causes this instruction raised, not on TRAPSTS changing.
  // TRAPSTS.EXCP is sticky and nothing in the model clears it between
  // instructions, so a rising-edge test went permanently quiet for any cause
  // whose bit was already latched: raise a cause with its MODE.EXCP_EN bit
  // clear, enable it, repeat the operation, and the second occurrence -- the
  // one hardware traps on -- was never reported.
  // Masks come from alu_exceptions.h, which is also what the classifiers and
  // the generated call sites use. A local copy here would keep checking the
  // old bits if the EXCP set ever widened.
  const uint32_t new_alu_causes = active->pending_alu_causes() & kAluExceptionTrapstsMask;
  if (new_alu_causes != 0) {
    const uint32_t enabled_alu_causes = alu_exception_trap_enables(*active);
    if ((new_alu_causes & enabled_alu_causes) != 0) {
      if (arch_is_rdna(arch())) {
        if (const auto config = trap_handler_config(*active); config && config->enabled()) {
          drain_async_window();
          if (deliver_rdna_alu_trap(*active, *config)) {
            if (active->instruction_execution_failed()) [[unlikely]] {
              fail_current_instruction();
              return IssueOutcome::Issued;
            }
            return finish_issue(IssueOutcome::Issued);
          }
        }
      } else if (alu_exception_handler_ && alu_exception_handler_(*active, false)) {
        return finish_issue(IssueOutcome::Issued);
      }
    }
  }

  // s_rfe follows the same target-minus-size convention as other control-flow
  // instructions. Publish the handler-driven stop only after the common PC
  // increment has produced the architectural return PC for CWSR serialization.
  // On GFX10 the trap handler explicitly restores application EXEC before s_rfe.
  if (trap_return && active->debug_halted() && active->trap_interrupt_sent()) {
    notify_trap_complete(*active);
  }

  // Watchpoints, after the access completed and the PC advanced (so the
  // serialized wave resumes at the next instruction). A memory fault is more
  // severe than a watchpoint and wins if both would fire on the same
  // instruction, which it does by returning above before reaching here.
  if (debug_probe && !active->debug_halted() && watchpoint_handler_) [[unlikely]] {
    for (const auto range : debug_ranges) {
      if (watchpoint_handler_(*active, range.address, range.bytes, dbg_is_write, dbg_is_atomic)) {
        break;
      }
    }
  }
  return finish_issue(IssueOutcome::Issued);
}

// Keep ordinary issue and step as concrete entry points. Async execution
// uses a separate entry selected when constructing the CU.
ComputeUnitCore::IssueOutcome
ComputeUnitCore::issue_instruction(Wavefront *active, InstructionVmSnapshot *&snapshot_slot) {
  return issue_instruction_impl<false>(active, snapshot_slot);
}

void ComputeUnitCore::flush_all(uint32_t vmid) {
  std::lock_guard lock(wave_state_mutex_);
  util::Logger::vm([&](auto &os) {
    if (l1_vector_.store_count() > 0) {
      os << std::format("CU {}@{} L1 stores: total={} active={} l2_writes={}", this->name(),
                        reinterpret_cast<uintptr_t>(this), l1_vector_.store_count(),
                        l1_vector_.store_active_count(), l1_vector_.store_l2_writes());
    }
  });
  flush_l1(vmid);
  l2_->flush_all(vmid);
}

void ComputeUnitCore::set_statistics(const stats::ScopeHandle &scope) {
  std::lock_guard<std::recursive_mutex> lock(wave_state_mutex_);
  statistics_.bind(scope);
  scalar_mem_pipeline_.set_statistics(scope, "scalar");
  global_mem_pipeline_.set_statistics(scope, "global");
  local_mem_pipeline_.set_statistics(scope, "local");
  tensor_dma_pipeline_.set_statistics(scope, "tensor");
}

void ComputeUnitCore::finish_statistics() {
  std::lock_guard<std::recursive_mutex> lock(wave_state_mutex_);
  scalar_mem_pipeline_.finish_statistics();
  global_mem_pipeline_.finish_statistics();
  local_mem_pipeline_.finish_statistics();
  tensor_dma_pipeline_.finish_statistics();
}

template <bool EnableAsync, bool Record>
[[gnu::always_inline]] inline bool
ComputeUnitCore::step_impl(MmaAdmissionCache *admission, uint32_t async_wave_size,
                           bool has_accvgprs, uint64_t selected_slots, uint64_t *issued,
                           IssueRecord *records) {
  // A wave reaching s_endpgm in this loop retires its workgroup; the guard sends
  // the CP its completion after the lock is released. See WaveStateGuard.
  WaveStateGuard wave_state_lock(*this);
  return step_locked<EnableAsync, Record>(wave_state_lock, admission, async_wave_size, has_accvgprs,
                                          selected_slots, issued, records);
}

template <bool EnableAsync, bool Record>
[[gnu::always_inline]] inline bool
ComputeUnitCore::step_locked(const WaveStateGuard &, MmaAdmissionCache *admission,
                             uint32_t async_wave_size, bool has_accvgprs, uint64_t selected_slots,
                             uint64_t *issued, IssueRecord *records) {
  tick_pipelines();
  update_wf_states();
  statistics_.step();

  // Resolve the calling thread's slot once for all waves in this step.
  // An out-of-line accessor stops dynamic TLS lookups from sinking into
  // the loop. Each issue still hides and restores the slot around callbacks.
  auto &snapshot_slot = instruction_snapshot_slot();
  for (uint32_t slot = 0; slot < active_slot_limit_; ++slot) {
    auto *wf = wfs_[slot].get();
    if (!wf) {
      continue;
    }
    if (statistics_.observes_waves() && !wf->is_halted()) [[unlikely]] {
      statistics_.active_wave();
      using Reason = ComputeStatistics::BlockedReason;
      if (wf->debug_stopped())
        statistics_.blocked_wave(Reason::DebugPaused);
      else if (wf->runtime_suspended())
        statistics_.blocked_wave(Reason::RuntimePaused);
      else if (wf->debug_paused())
        statistics_.blocked_wave(Reason::StatusHalted);
      else {
        switch (wf->state()) {
        case WfState::WAITCNT:
          statistics_.blocked_wave(Reason::Waitcnt);
          break;
        case WfState::BARRIER:
          statistics_.blocked_wave(Reason::Barrier);
          break;
        case WfState::GWS_WAIT:
          statistics_.blocked_wave(Reason::GwsWait);
          break;
        case WfState::EXPORT_WAIT:
          statistics_.blocked_wave(Reason::ExportWait);
          break;
        case WfState::PARAM_WAIT:
          statistics_.blocked_wave(Reason::ParamWait);
          break;
        case WfState::VM_RETRY:
          statistics_.blocked_wave(Reason::VmRetry);
          break;
        case WfState::ENDING:
          statistics_.blocked_wave(Reason::Ending);
          break;
        case WfState::MEMORY_TRAP:
          statistics_.blocked_wave(Reason::MemoryTrap);
          break;
        case WfState::PRE_LAUNCH:
          statistics_.blocked_wave(Reason::PreLaunch);
          break;
        case WfState::RUNNING:
          if (!wf->debug_single_step()) {
            if (wf->nop_ready_cycle_ > cycle_counter_)
              statistics_.blocked_wave(Reason::NotReady);
            else if (wf->sleep_cycles() != 0)
              statistics_.blocked_wave(Reason::Sleep);
          }
          break;
        case WfState::HALTED:
          break;
        }
      }
    }
    if (wf->state() == WfState::RUNNING && !wf->debug_paused()) {
      // Burn down an in-flight S_SLEEP before issuing anything else. A
      // single-step request cancels the remainder instead of spending the
      // debugger's one step on it, which would look like a hung wave.
      if (wf->nop_ready_cycle_ > cycle_counter_ && !wf->debug_single_step()) {
        continue;
      }
      if (wf->sleep_cycles() != 0) {
        if (!wf->debug_single_step()) {
          wf->tick_sleep();
          continue;
        }
        wf->set_sleep_cycles(0);
      }
      const uint64_t slot_bit = uint64_t{1} << wf->wf_id();
      if ((selected_slots & slot_bit) == 0) {
        continue;
      }
      // An unmaskable memory fault or accepted ALU trap takes priority over single-step.
      const auto higher_priority_trap_pending = [&] {
        return wf->pending_traps_ & (Wavefront::kUnmaskableMemoryTrap | Wavefront::kAluTrap);
      };
      const bool single_step = wf->debug_single_step() && !higher_priority_trap_pending();
      const uint64_t step_pc = wf->pc;
      bool retired = false;
      if constexpr (Record) {
        static_assert(!EnableAsync);
        IssueRecord local;
        auto &record = records ? records[wf->wf_id()] : local;
        record.pc = step_pc;
        record.generation = wf->dispatch_generation();
        record.word_count = 0;
        record.charges.size = 0;
        record.routed_responses.reset();
        retired = issue_instruction_impl<false, false, true>(wf, snapshot_slot, {}, {}, &record) ==
                  IssueOutcome::Issued;
        if (!records && retired) {
          static_assert(DecodedInstructionCache::kNumWords <= Wavefront::kMaxIssuedEncodingWords);
          wf->begin_issue_record();
          wf->record_issued_encoding(record.pc, record.encoding());
          for (uint8_t i = 0; i < record.charges.size; ++i)
            wf->record_issue_charge(record.charges.types[i]);
          wf->end_issue_record();
        }
      } else if constexpr (!EnableAsync) {
        // Keep fresh snapshot storage and debugger probes out of the wave
        // loop. Sample the debugger only after ruling out pre-fetch callbacks.
        if (wf->vm_access() && gpu_vm_ && !wf->pending_traps_ && !debug_active()) [[likely]] {
          retired = issue_instruction_impl<false, true>(wf, snapshot_slot) == IssueOutcome::Issued;
        } else {
          retired = issue_instruction(wf, snapshot_slot) == IssueOutcome::Issued;
        }
      } else if (single_step) {
        // A single-step wave must report the result of this attempt, including
        // clause admission stalls where the wave remains runnable at the same PC.
        retired = issue_instruction(wf, snapshot_slot) == IssueOutcome::Issued;
      } else {
        issue_async_instruction(wf, admission, async_wave_size, has_accvgprs);
      }
      if constexpr (EnableAsync) {
        if (admission && wf->is_halted()) {
          admission->flush();
        }
      } else if (retired && issued) {
        *issued |= slot_bit;
      }
      // A skipped instruction can advance PC without issuing an operation.
      if (single_step && !higher_priority_trap_pending() && (retired || wf->pc != step_pc) &&
          !wf->in_trap_handler() && !wf->debug_halted() && single_step_handler_) {
        single_step_handler_(*wf);
      }
      // A graphics grant comes from the frontend between quanta.
      if (wf->state() == WfState::EXPORT_WAIT || wf->state() == WfState::PARAM_WAIT) {
        request_functional_yield();
      }
    }
  }

  if (!gws_progress_batch_active_) {
    publish_gws_instruction_progress();
  }

  ++step_count_;
  if constexpr (util::Logger::group_enabled(util::Logger::GROUP_CP)) {
    if ((step_count_ & 0xFFFFF) == 0) {
      util::Logger::cp([&](auto &os) {
        os << std::format("CU[{}] steps={}M", full_path(), step_count_ >> 20);
        for (auto &wf : wfs_) {
          if (!wf) {
            continue;
          }
          auto st = wf->state();
          // Include GWS_WAIT: a CU keeps stepping with parked GWS waves, so omitting
          // them hides their PCs exactly when a stalled rendezvous is being probed.
          if (st == WfState::RUNNING || st == WfState::WAITCNT || st == WfState::BARRIER ||
              st == WfState::GWS_WAIT || st == WfState::PRE_LAUNCH) {
            os << std::format(" wf{}:pc={:#x}:{}", wf->wf_id(), wf->pc,
                              st == WfState::RUNNING      ? "R"
                              : st == WfState::WAITCNT    ? "W"
                              : st == WfState::GWS_WAIT   ? "G"
                              : st == WfState::PRE_LAUNCH ? "P"
                                                          : "B");
          }
        }
      });
    }
  }

  if constexpr (Record) {
    if (!records) {
      // A selected wave can still be sleeping, stalled or skipped. Discard
      // its previous issue record so a driver cannot mistake it for this cycle.
      for (uint64_t pending = selected_slots & ~*issued; pending; pending &= pending - 1) {
        const auto slot = static_cast<size_t>(std::countr_zero(pending));
        if (slot < wfs_.size() && wfs_[slot]) {
          wfs_[slot]->begin_issue_record();
          wfs_[slot]->end_issue_record();
        }
      }
    }
  }
  return has_runnable_wfs();
}

bool ComputeUnitCore::WaveStateGuard::advance(uint32_t &remaining) {
  // Bound lock ownership even for an unlimited quantum. Completion and fault
  // notices leave the guard immediately, before the next step or yield test.
  constexpr uint32_t kLockBatchSteps = 16;
  const uint32_t limit = std::min(remaining, kLockBatchSteps);
  uint32_t steps = 0;
  while (steps < limit) {
    if (!cu_.step_locked<false>(*this, nullptr, 0, false, ~uint64_t{0}, nullptr)) {
      remaining -= steps;
      return false;
    }
    ++steps;
    if (steps == limit || cu_.functional_yield_requested_ ||
        cu_.has_pending_execution_notifications() || cu_.debug_active()) {
      break;
    }
  }
  remaining -= steps;
  return true;
}

bool ComputeUnitCore::step() {
  uint32_t remaining = 1;
  return WaveStateGuard(*this).advance(remaining);
}

MemoryPipeline::WaitCounterTokens ComputeUnitCore::issue_charges(uint32_t slot) const {
  MemoryPipeline::WaitCounterTokens tokens;
  if (slot >= wfs_.size() || !wfs_[slot]) {
    return tokens;
  }
  // The record holds no more than the tokens do; see MemoryPipeline.
  const std::span<const WaitCounterType> charges = wfs_[slot]->issue_charges();
  std::ranges::copy(charges, tokens.types.begin());
  tokens.size = static_cast<uint8_t>(charges.size());
  return tokens;
}

ComputeUnitCore::IssuedInstruction ComputeUnitCore::issued_instruction(uint32_t slot) const {
  if (slot >= wfs_.size() || !wfs_[slot]) {
    return {};
  }
  return {.pc = wfs_[slot]->issued_pc(), .encoding = wfs_[slot]->issued_encoding()};
}

uint32_t ComputeUnitCore::instruction_fetch_bytes(rocjitsu::IsaFamily arch, uint32_t first_word) {
  // GFX10 MIMG has a two-bit NSA count at bits 2:1. Only NSA=3 needs a fifth
  // word; shorter instructions must not fetch beyond the normal window.
  constexpr uint32_t kMimgEncodingAndNsaMask = 0xfc000006u;
  constexpr uint32_t kMimgWithThreeNsaWords = 0xf0000006u;
  const bool fifth_word =
      (arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2) &&
      (first_word & kMimgEncodingAndNsaMask) == kMimgWithThreeNsaWords;
  return InstructionCache::kFetchBytes + (fifth_word ? sizeof(uint32_t) : 0);
}

uint64_t ComputeUnitCore::run_issue_cycle(uint64_t selected_slots, std::span<IssueRecord> records) {
  // A standalone driver may also have disabled local ticks without
  // registering a worker pool. Preserve that single-threaded entry point.
  const bool valid = wfs_.size() <= 64 && (!engine() || pool_driven()) && !dispatch_worker_owned_ &&
                     (records.empty() || records.size() >= wfs_.size());
  assert(valid && "issue cycle requires exclusive execution and storage for every slot");
  if (!valid)
    return 0;
  const InstructionFetchScope fetch_scope(*this);
  uint64_t issued = 0;
  (void)step_impl<false, true>(nullptr, 0, false, selected_slots, &issued,
                               records.empty() ? nullptr : records.data());
  return issued;
}

bool ComputeUnitCore::issue_cycle_idle() const {
  // A plain lock rather than WaveStateGuard: this changes no wave, so it has
  // no CP completion to deliver on release.
  std::lock_guard<std::recursive_mutex> lock(wave_state_mutex_);
  // tick_pipelines() retries retained work every cycle.
  if (!scalar_mem_pipeline_.empty() || !global_mem_pipeline_.empty() ||
      !local_mem_pipeline_.empty() || !tensor_dma_pipeline_.empty()) {
    return false;
  }
  // GWS waiters are polled and charged their wait budget every cycle, and
  // issued GWS progress is still to be published.
  if (gws_device_->any_parked() || !gws_progress_processes_.empty() ||
      !gws_step_progress_processes_.empty()) {
    return false;
  }
  // Wave statistics sample every wave every cycle.
  if (statistics_.observes_waves()) {
    return false;
  }
  // What update_wf_states() and step_impl() would change; see the header.
  for (uint32_t slot = 0; slot < active_slot_limit_; ++slot) {
    const Wavefront *wf = wfs_[slot].get();
    if (!wf) {
      continue;
    }
    if (!wf->issue_cycle_idle() || workgroup_barrier_releasable(*wf)) {
      return false;
    }
  }
  return true;
}

void ComputeUnitCore::skip_idle_issue_cycles(uint64_t cycles) {
  WaveStateGuard wave_state_lock(*this);
  assert(issue_cycle_idle() && "skipping issue cycles that would change the CU");
  // The skipped cycles are cycle_counter_ + 1 through last, each numbered by
  // cycle_counter_ after that cycle's increment.
  if (cycles == 0)
    return;
  const uint64_t last = cycle_counter_ + cycles;
  assert(last > cycle_counter_);
  for (uint32_t slot = 0; slot < active_slot_limit_; ++slot) {
    if (Wavefront *wf = wfs_[slot].get()) {
      wf->skip_idle_sleep(cycle_counter_ + 1, last);
    }
  }
  cycle_counter_ = last;
  step_count_ += cycles;
  statistics_.step(cycles);
}

// Clang 17 and 18 do not emit this specialization for the local class in
// create_functional_cu; keep it explicit for the supported toolchain floor.
template bool ComputeUnitCore::step_impl<true>(MmaAdmissionCache *, uint32_t, bool, uint64_t,
                                               uint64_t *, IssueRecord *);

// Explicit template instantiations for all AMDGPU ISAs and execution modes.
#define ROCJITSU_GET_ISA_TARGET_DESCRIPTOR(descriptor)                                             \
  template class IsaExecComputeUnit<simdojo::ExecMode::FUNCTIONAL,                                 \
                                    IsaTrait<descriptor.family>::type>;                            \
  template class IsaExecComputeUnit<simdojo::ExecMode::CLOCKED, IsaTrait<descriptor.family>::type>;
#include "rocjitsu/cu_providers.inc"
#undef ROCJITSU_GET_ISA_TARGET_DESCRIPTOR

} // namespace amdgpu
} // namespace rocjitsu
