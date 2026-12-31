// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/mes/mes_engine.h"

#include "rocjitsu/vm/amdgpu/aql/aql_packet_types.h"
#include "rocjitsu/vm/amdgpu/mes/mes_protocol.h"

#include "rocjitsu/vm/amdgpu/queue_registers.h"
#include "rocjitsu/vm/amdgpu/sdma_queue_binding_factory.h"
#include "util/log.h"

#include <algorithm>
#include <array>
#include <bit>
#include <format>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

namespace rocjitsu::amdgpu {
namespace {

constexpr uint32_t kMesManagedQueueIdBase = uint32_t{1} << 31;

} // namespace

bool MesEngine::attach_frontend(std::string diagnostic_name,
                                std::shared_ptr<SdmaQueueBindingFactory> sdma_queue_binding_factory,
                                InterruptSink interrupt_sink, MesFrontendCallbacks callbacks) {
  reap_orphaned_address_spaces();
  if (frontend_attached_ || !mapped_queues_.empty() || !pending_mes_frames_.empty()) {
    return false;
  }
  diagnostic_name_ = std::move(diagnostic_name);
  sdma_queue_binding_factory_ = std::move(sdma_queue_binding_factory);
  interrupt_sink_ = std::move(interrupt_sink);
  callbacks_ = std::move(callbacks);
  frontend_attached_ = true;
  return true;
}

bool MesEngine::detach_frontend() {
  if (!mapped_queues_.empty() || !pending_mes_frames_.empty()) {
    return false;
  }
  // An address-space unregister can be refused while another core client still
  // holds a queue reference. The GpuVm binding then owns its own retained
  // backing and lifetime; it must not keep this frontend's MES bookkeeping or
  // prevent an unrelated replacement frontend from attaching after the holder
  // releases and unregisters it.
  for (const auto &[process_id, address_space] : address_spaces_) {
    (void)process_id;
    orphaned_address_spaces_.push_back(address_space.handle);
  }
  address_spaces_.clear();
  sdma_queue_binding_factory_ = nullptr;
  interrupt_sink_ = {};
  callbacks_ = {};
  diagnostic_name_ = "MES";
  frontend_attached_ = false;
  return true;
}

bool MesEngine::reset() {
  if (!teardown_queues()) {
    return false;
  }
  next_queue_ordinal_ = 0;
  return true;
}

bool MesEngine::teardown_queues() {
  reap_orphaned_address_spaces();
  // Teardown is a transaction boundary: once it starts destroying queue state,
  // no pre-reset semantic may later publish success through a retained snapshot,
  // even if destruction makes partial progress and the caller reports failure.
  pending_mes_frames_.clear();

  bool complete = true;
  for (std::vector<Queue>::iterator queue = mapped_queues_.begin();
       queue != mapped_queues_.end();) {
    bool released = true;
    if (queue->queue_handle) {
      released = static_cast<bool>(
          queue_registry_.unregister_queue(queue->queue_handle, QueueCloseMode::ForceCancel));
    }
    if (!released) {
      complete = false;
      ++queue;
      continue;
    }
    queue = mapped_queues_.erase(queue);
  }

  for (std::unordered_map<uint32_t, AddressSpace>::iterator address_space = address_spaces_.begin();
       address_space != address_spaces_.end();) {
    const uint32_t process_id = address_space->first;
    const bool still_used =
        std::ranges::any_of(mapped_queues_, [process_id](const Queue &candidate) {
          return candidate.process_id == process_id && candidate.address_space;
        });
    if (still_used || !gpu_vm_.unregister_address_space(address_space->second.handle)) {
      complete = false;
      ++address_space;
      continue;
    }
    address_space = address_spaces_.erase(address_space);
  }
  return complete;
}

void MesEngine::reap_orphaned_address_spaces() {
  std::erase_if(orphaned_address_spaces_, [this](AddressSpaceHandle handle) {
    return !gpu_vm_.lookup(handle) || gpu_vm_.unregister_address_space(handle);
  });
}

MesEngine::Queue MesEngine::kernel_queue(const ComputeHqd &queue) {
  return {
      .ring_base = queue.ring_base,
      .read_pointer_address = queue.read_pointer_address,
      .write_pointer_address = queue.write_pointer_address,
      .ring_dwords = queue.ring_dwords,
      .doorbell_offset = queue.doorbell_offset,
      .active = queue.active,
      .aql = false,
      .address_space = {},
      .queue_handle = {},
      .kind = MesQueueKind::Mes,
  };
}

MesEngine::QueueLookup MesEngine::queue_from_mqd(uint64_t mqd_address, MesQueueKind kind,
                                                 const amdgpu::GpuVmAccess &gart_access) const {
  if (kind == MesQueueKind::Sdma) {
    SdmaMqd mqd{};
    const VmAccessOutcome outcome = protocol_.read_sdma(gart_access, mqd_address, mqd);
    if (outcome != VmAccessOutcome::Complete) {
      return {outcome, std::nullopt};
    }
    return {outcome, Queue{
                         .ring_base = mqd.ring.base_address,
                         .read_pointer_address = mqd.ring.read_pointer_address,
                         .write_pointer_address = mqd.write_pointer_address,
                         .initial_read_pointer = mqd.ring.read_pointer,
                         .mqd_address = mqd_address,
                         .ring_dwords = mqd.ring.size_bytes / sizeof(uint32_t),
                         .doorbell_offset = mqd.ring.doorbell_offset,
                         .engine_id = mqd.engine_id,
                         .sdma_context_switch_status = mqd.context_switch_status,
                         .active = true,
                         .address_space = {},
                         .queue_handle = {},
                         .kind = kind,
                     }};
  }

  ComputeMqd mqd{};
  const VmAccessOutcome outcome = protocol_.read_compute(gart_access, mqd_address, mqd);
  if (outcome != VmAccessOutcome::Complete) {
    return {outcome, std::nullopt};
  }
  return {outcome, Queue{
                       .ring_base = mqd.hqd.ring_base,
                       .read_pointer_address = mqd.hqd.read_pointer_address,
                       .write_pointer_address = mqd.hqd.write_pointer_address,
                       .mqd_address = mqd_address,
                       .ring_dwords = mqd.hqd.ring_dwords,
                       .doorbell_offset = mqd.hqd.doorbell_offset,
                       .compute_error = mqd.error,
                       // ADD_QUEUE activates the MQD even with HQD_ACTIVE and DOORBELL_EN clear.
                       .active = true,
                       .aql = mqd.aql,
                       .address_space = {},
                       .queue_handle = {},
                       .kind = kind,
                   }};
}

bool MesEngine::bind_process_address_space(Queue &queue,
                                           std::shared_ptr<PhysicalMemoryAccess> physical_memory,
                                           bool &created_address_space) {
  created_address_space = false;
  if (queue.page_table_base == 0 || physical_memory == nullptr) {
    return false;
  }

  std::unordered_map<uint32_t, AddressSpace>::iterator existing_address_space =
      address_spaces_.find(queue.process_id);
  if (existing_address_space == address_spaces_.end()) {
    InterruptSubscription fault_subscription = callbacks_.make_vm_fault_subscription();
    const InterruptSink fault_sink = fault_subscription.sink();
    std::function<void(uint64_t, VmAccessKind)> fault_reporter;
    if (fault_sink) {
      fault_reporter = [fault_sink, process_id = queue.process_id](uint64_t address,
                                                                   VmAccessKind access) {
        fault_sink.report_vm_fault(process_id, address, access);
      };
    }
    const amdgpu::AddressSpaceHandle handle = gpu_vm_.register_unrouted_gfx_address_space(
        queue.process_id, queue.page_table_base, physical_memory, std::move(fault_reporter));
    if (!handle) {
      return false;
    }
    existing_address_space =
        address_spaces_
            .emplace(queue.process_id,
                     AddressSpace{.handle = handle,
                                  .page_table_base = queue.page_table_base,
                                  .process_context_address = queue.process_context_address,
                                  .vm_fault_subscription = std::move(fault_subscription)})
            .first;
    created_address_space = true;
  } else {
    AddressSpace &address_space = existing_address_space->second;
    if (address_space.process_context_address != 0 && queue.process_context_address != 0 &&
        address_space.process_context_address != queue.process_context_address) {
      return false;
    }
    // ADD_QUEUE consumes the process binding; it does not own an already-live
    // PASID's root transition. UPDATE_ROOT_PAGE_TABLE performs that operation
    // explicitly. Rejecting a mismatched root here keeps every existing queue
    // on its committed translation until that separate transaction succeeds.
    if (address_space.page_table_base != queue.page_table_base) {
      return false;
    }
  }

  queue.address_space = existing_address_space->second.handle;
  return true;
}

std::optional<AddressSpaceHandle>
MesEngine::process_address_space_for_test(uint32_t process_id) const {
  const auto address_space = address_spaces_.find(process_id);
  return address_space == address_spaces_.end()
             ? std::nullopt
             : std::optional<AddressSpaceHandle>(address_space->second.handle);
}

bool MesEngine::update_process_address_space(uint64_t process_context_address,
                                             uint64_t page_table_base,
                                             std::shared_ptr<PhysicalMemoryAccess> memory) {
  if (process_context_address == 0 || page_table_base == 0 || memory == nullptr) {
    return false;
  }

  std::unordered_map<uint32_t, AddressSpace>::iterator matching = address_spaces_.end();
  for (std::unordered_map<uint32_t, AddressSpace>::iterator candidate = address_spaces_.begin();
       candidate != address_spaces_.end(); ++candidate) {
    if (candidate->second.process_context_address != process_context_address) {
      continue;
    }
    if (matching != address_spaces_.end()) {
      return false;
    }
    matching = candidate;
  }
  if (matching == address_spaces_.end()) {
    return false;
  }

  if (!gpu_vm_.replace_gfx_address_space_root(matching->second.handle, page_table_base,
                                              std::move(memory))) {
    return false;
  }

  matching->second.page_table_base = page_table_base;
  for (Queue &queue : mapped_queues_) {
    if (queue.address_space == matching->second.handle) {
      queue.page_table_base = page_table_base;
    }
  }
  return true;
}

bool MesEngine::register_compute_queue(Queue &queue) {
  const auto layout = queue_ring_layout_from_dwords(
      queue.ring_base, queue.ring_dwords, queue.read_pointer_address, queue.write_pointer_address);
  if (!layout || next_queue_ordinal_ >= kMesManagedQueueIdBase) {
    return false;
  }
  const QueuePacketFormat format = queue.aql ? QueuePacketFormat::Aql : QueuePacketFormat::Pm4;
  Pm4PacketCallbacks callbacks;
  if (!queue.aql) {
    callbacks.write_uconfig_register = [writer = callbacks_.pm4_uconfig_writer()](uint64_t dword,
                                                                                  uint32_t value) {
      return writer && writer(dword, value) ? Pm4RegisterWriteStatus::Complete
                                            : Pm4RegisterWriteStatus::Rejected;
    };
  }
  std::optional<QueueRegistrationRequest> request = compute_bindings_.make_compute_request(
      next_queue_ordinal_, format, *layout, std::move(callbacks));
  if (!request) {
    return false;
  }
  queue.queue_id = kMesManagedQueueIdBase | next_queue_ordinal_;
  request->identity = {.address_space = queue.address_space,
                       .interrupt_sink = interrupt_sink_,
                       .process_id = queue.process_id,
                       .process_identity_kind = ProcessIdentityKind::Pasid,
                       .queue_id = queue.queue_id};
  request->doorbell =
      callbacks_.queue_doorbell(static_cast<uint32_t>(queue.doorbell_offset), format);
  request->initially_terminal =
      queue.aql && (queue.compute_error & protocol_.compute_aql_error_mask) != 0;
  queue.queue_handle = queue_registry_.register_queue(*request);
  return static_cast<bool>(queue.queue_handle);
}

bool MesEngine::register_sdma_queue(Queue &queue) {
  const auto layout = queue_ring_layout_from_dwords(
      queue.ring_base, queue.ring_dwords, queue.read_pointer_address, queue.write_pointer_address);
  if (sdma_queue_binding_factory_ == nullptr || !layout ||
      next_queue_ordinal_ >= kMesManagedQueueIdBase) {
    return false;
  }
  queue.queue_id = kMesManagedQueueIdBase | next_queue_ordinal_;
  queue.queue_handle = queue_registry_.register_queue({
      .identity = {.address_space = queue.address_space,
                   .interrupt_sink = interrupt_sink_,
                   .process_id = queue.process_id,
                   .queue_id = queue.queue_id},
      .ring = *layout,
      .doorbell = callbacks_.queue_doorbell(static_cast<uint32_t>(queue.doorbell_offset),
                                            QueuePacketFormat::Sdma),
      .binding_factory = sdma_queue_binding_factory_,
      .initial_consumer_cursor = queue.initial_read_pointer,
      .initially_terminal = (queue.sdma_context_switch_status & protocol_.sdma_terminal_mask) != 0,
      .engine_id = queue.engine_id,
      .type = amdgpu::QueueType::Sdma,
      .packet_format = amdgpu::QueuePacketFormat::Sdma,
  });
  return static_cast<bool>(queue.queue_handle);
}

void MesEngine::rollback_created_address_space(const Queue &queue, bool created_address_space) {
  if (!created_address_space || !queue.address_space) {
    return;
  }
  (void)gpu_vm_.unregister_address_space(queue.address_space);
  address_spaces_.erase(queue.process_id);
}

void MesEngine::release_unused_address_space(uint32_t process_id) {
  const bool process_still_used =
      std::ranges::any_of(mapped_queues_, [process_id](const Queue &candidate) {
        return candidate.process_id == process_id && candidate.address_space;
      });
  if (process_still_used) {
    return;
  }
  const std::unordered_map<uint32_t, AddressSpace>::iterator address_space =
      address_spaces_.find(process_id);
  if (address_space != address_spaces_.end() &&
      gpu_vm_.unregister_address_space(address_space->second.handle)) {
    address_spaces_.erase(address_space);
  }
}

VmAccessOutcome MesEngine::commit_queue(Queue queue, bool created_address_space) {
  util::Logger::cp([&](auto &os) {
    os << std::format("{}: map queue kind={} ring={:#x} rptr={:#x} wptr={:#x} pt={:#x} "
                      "dwords={} doorbell={:#x} active={} aql={}",
                      diagnostic_name_, static_cast<unsigned>(queue.kind), queue.ring_base,
                      queue.read_pointer_address, queue.write_pointer_address,
                      queue.page_table_base, queue.ring_dwords, queue.doorbell_offset, queue.active,
                      queue.aql);
  });
  // A retained publication is identified by this doorbell and its queue
  // configuration. Replacing that queue would either strand the journal or let
  // it acknowledge work against a different queue generation.
  if (pending_mes_frames_.contains(queue.doorbell_offset)) {
    if (queue.queue_handle) {
      (void)queue_registry_.unregister_queue(queue.queue_handle, QueueCloseMode::ForceCancel);
    }
    rollback_created_address_space(queue, created_address_space);
    return VmAccessOutcome::Unavailable;
  }
  const std::vector<Queue>::iterator existing =
      std::ranges::find(mapped_queues_, queue.doorbell_offset, &Queue::doorbell_offset);
  if (existing == mapped_queues_.end()) {
    mapped_queues_.push_back(queue);
    if (queue.queue_handle) {
      ++next_queue_ordinal_;
    }
    if (queue.address_space && queue.process_context_address != 0) {
      AddressSpace &address_space = address_spaces_.at(queue.process_id);
      if (address_space.process_context_address == 0) {
        address_space.process_context_address = queue.process_context_address;
      }
    }
    return VmAccessOutcome::Complete;
  }

  const Queue replaced = *existing;
  QueueCloseResult detached{.found = true, .status = QueueCloseStatus::Closed};
  if (replaced.queue_handle) {
    detached = queue_registry_.unregister_queue(replaced.queue_handle);
  }
  if (!detached) {
    if (queue.queue_handle) {
      (void)queue_registry_.unregister_queue(queue.queue_handle, QueueCloseMode::ForceCancel);
    }
    rollback_created_address_space(queue, created_address_space);
    return detached.status == QueueCloseStatus::Busy ? VmAccessOutcome::Unavailable
                                                     : VmAccessOutcome::Faulted;
  }

  *existing = queue;
  if (queue.queue_handle) {
    ++next_queue_ordinal_;
  }
  if (queue.address_space && queue.process_context_address != 0) {
    AddressSpace &address_space = address_spaces_.at(queue.process_id);
    if (address_space.process_context_address == 0) {
      address_space.process_context_address = queue.process_context_address;
    }
  }
  if (replaced.process_id != queue.process_id) {
    release_unused_address_space(replaced.process_id);
  }
  return VmAccessOutcome::Complete;
}

VmAccessOutcome MesEngine::remove_queue(uint64_t doorbell_offset, PendingMesFrame &pending) {
  // Destruction of the queue that owns a pending frame would remove the only
  // route by which its completion/read-pointer publication can resume.
  if (pending_mes_frames_.contains(doorbell_offset)) {
    return VmAccessOutcome::Unavailable;
  }

  const std::vector<Queue>::iterator queue =
      std::ranges::find(mapped_queues_, doorbell_offset, &Queue::doorbell_offset);
  if (queue == mapped_queues_.end()) {
    return VmAccessOutcome::Malformed;
  }

  const uint32_t process_id = queue->process_id;
  if (queue->queue_handle) {
    // A lost peer can leave compute work pending during process exit. Stop
    // unfinished work only after committed queue publication is clear.
    const QueueCloseResult closed =
        queue_registry_.unregister_queue(queue->queue_handle, QueueCloseMode::Preempt);
    if (!closed) {
      return closed.status == QueueCloseStatus::Busy ? VmAccessOutcome::Unavailable
                                                     : VmAccessOutcome::Faulted;
    }
    if (queue->kind == MesQueueKind::Compute && queue->aql && closed.preemption.terminal) {
      util::Logger::warn(std::format("{}: removed AQL queue at doorbell {:#x} cannot be resumed",
                                     diagnostic_name_, doorbell_offset));
      pending.aql_error_ = AqlQueueError{queue->mqd_address,
                                         queue->compute_error | protocol_.compute_aql_error_mask};
    }
    if (queue->kind == MesQueueKind::Sdma && closed.preemption.consumer_cursor) {
      pending.sdma_save_ =
          SdmaQueueSave{queue->mqd_address, *closed.preemption.consumer_cursor, std::nullopt};
      if (closed.preemption.terminal) {
        pending.sdma_save_->context_switch_status =
            queue->sdma_context_switch_status | protocol_.sdma_terminal_mask;
      }
    }
  }
  if (!queue->queue_handle && queue->kind == MesQueueKind::Sdma) {
    return VmAccessOutcome::Faulted;
  }
  mapped_queues_.erase(queue);

  release_unused_address_space(process_id);
  return VmAccessOutcome::Complete;
}

DoorbellDisposition MesEngine::process_queue(Queue queue, uint64_t write_pointer,
                                             const MesDoorbellContext &context) {
  switch (queue.kind) {
  case MesQueueKind::Mes:
    return process_mes_queue(queue, write_pointer, context);
  case MesQueueKind::Compute:
  case MesQueueKind::Sdma:
    return DoorbellDisposition::Faulted;
  }
  return DoorbellDisposition::Faulted;
}

amdgpu::VmAccessOutcome MesEngine::execute_mes_semantic(const MesOperation &operation,
                                                        const MesDoorbellContext &context,
                                                        PendingMesFrame &pending) {
  if (const auto *add = std::get_if<MesAddQueue>(&operation)) {
    reap_orphaned_address_spaces();
    const uint64_t mqd_address = add->mqd_address;
    // A second MES ring can restore this MQD while the first is retrying its save.
    for (const auto &[doorbell, other] : pending_mes_frames_) {
      if ((other.sdma_save_ && other.sdma_save_->mqd_address == mqd_address) ||
          (other.aql_error_ && other.aql_error_->mqd_address == mqd_address)) {
        return other.phase_ == MesFramePhase::Terminal ? other.terminal_outcome_
                                                       : VmAccessOutcome::Unavailable;
      }
    }
    QueueLookup lookup = queue_from_mqd(mqd_address, add->kind, pending.access_);
    if (lookup.outcome_ != amdgpu::VmAccessOutcome::Complete || !lookup.queue_) {
      util::Logger::warn(std::format("{}: cannot read the MES ADD_QUEUE MQD at {:#x}",
                                     diagnostic_name_, mqd_address));
      return lookup.outcome_;
    }
    Queue &mapped = *lookup.queue_;
    mapped.page_table_base = add->page_table_base;
    mapped.process_context_address = add->process_context_address;
    // MES's process_id is the PASID. CP_HQD_VMID is a hardware VMID and is
    // still zero in the MQD when the driver hands the queue to MES, before
    // firmware would assign one.
    mapped.process_id = add->process_id;
    bool created_address_space = false;
    std::shared_ptr<PhysicalMemoryAccess> physical_memory;
    if (mapped.kind == MesQueueKind::Compute || mapped.kind == MesQueueKind::Sdma) {
      physical_memory = context.make_physical_memory();
    }
    const bool aql_error = mapped.kind == MesQueueKind::Compute && mapped.aql &&
                           (mapped.compute_error & protocol_.compute_aql_error_mask) != 0;
    uint64_t aql_write_index = 0;
    if (mapped.kind == MesQueueKind::Compute && mapped.aql && !aql_error &&
        add->write_pointer_mc != 0) {
      const AtomicLoadResult loaded =
          pending.access_.atomic_load(add->write_pointer_mc, sizeof(uint64_t));
      if (loaded.outcome != VmAccessOutcome::Complete) {
        return loaded.outcome;
      }
      aql_write_index = loaded.value;
    }
    if (mapped.kind == MesQueueKind::Compute &&
        !bind_process_address_space(mapped, physical_memory, created_address_space)) {
      util::Logger::warn(std::format("{}: cannot attach compute queue at doorbell {:#x}",
                                     diagnostic_name_, mapped.doorbell_offset));
      return amdgpu::VmAccessOutcome::Faulted;
    }
    if (mapped.kind == MesQueueKind::Sdma) {
      mapped.doorbell_offset = add->doorbell_offset;
      if (add->ring_dwords != 0) {
        mapped.ring_dwords = add->ring_dwords;
      }
      // KFD restores without ringing the doorbell. Sample the producer even
      // when RPTR is zero, since a submission may arrive while evicted. The
      // ADD_QUEUE buffer is in VMID 0; the MQD poll address is in the process VM.
      uint64_t producer = mapped.initial_read_pointer;
      const uint64_t write_pointer_mc = add->write_pointer_mc;
      if (write_pointer_mc != 0 &&
          (mapped.sdma_context_switch_status & protocol_.sdma_terminal_mask) == 0) {
        const AtomicLoadResult loaded =
            pending.access_.atomic_load(write_pointer_mc, sizeof(uint64_t));
        if (loaded.outcome != VmAccessOutcome::Complete) {
          return loaded.outcome;
        }
        producer = loaded.value;
      }
      if (!bind_process_address_space(mapped, std::move(physical_memory), created_address_space) ||
          !register_sdma_queue(mapped)) {
        rollback_created_address_space(mapped, created_address_space);
        util::Logger::warn(std::format("{}: cannot attach SDMA queue at doorbell {:#x}",
                                       diagnostic_name_, mapped.doorbell_offset));
        return amdgpu::VmAccessOutcome::Faulted;
      }
      if (producer > mapped.initial_read_pointer) {
        pending.queue_resume_ = QueueResume{mapped.queue_handle, producer};
      }
    }
    if (mapped.kind == MesQueueKind::Compute) {
      const bool registered = register_compute_queue(mapped);
      if (!registered) {
        rollback_created_address_space(mapped, created_address_space);
        util::Logger::warn(std::format("{}: cannot attach {} queue at doorbell {:#x}",
                                       diagnostic_name_, mapped.aql ? "AQL" : "PM4",
                                       mapped.doorbell_offset));
        return amdgpu::VmAccessOutcome::Faulted;
      }
      // An explicit AQL doorbell names the last packet, not the next cursor.
      if (aql_write_index != 0) {
        pending.queue_resume_ = QueueResume{mapped.queue_handle, aql_write_index - 1};
      }
    }
    const amdgpu::VmAccessOutcome committed = commit_queue(mapped, created_address_space);
    if (committed != amdgpu::VmAccessOutcome::Complete) {
      util::Logger::warn(std::format("{}: cannot commit queue at doorbell {:#x}", diagnostic_name_,
                                     mapped.doorbell_offset));
      return committed;
    }
    if (aql_error) {
      pending.queue_exception_ = QueueException{mapped.process_id, mapped.doorbell_offset};
    }
  } else if (const auto *remove = std::get_if<MesRemoveQueue>(&operation)) {
    const uint64_t doorbell_offset = remove->doorbell_offset;
    const amdgpu::VmAccessOutcome removed = remove_queue(doorbell_offset, pending);
    if (removed != amdgpu::VmAccessOutcome::Complete) {
      util::Logger::warn(std::format("{}: cannot remove queue at doorbell {:#x}", diagnostic_name_,
                                     doorbell_offset));
      return removed;
    }
  } else if (const auto *update = std::get_if<MesUpdateRoot>(&operation)) {
    const uint64_t page_table_base = update->page_table_base;
    const uint64_t process_context_address = update->process_context_address;
    std::shared_ptr<PhysicalMemoryAccess> physical_memory = context.make_physical_memory();
    if (!update_process_address_space(process_context_address, page_table_base,
                                      std::move(physical_memory))) {
      util::Logger::warn(std::format("{}: cannot update root {:#x} for process context {:#x}",
                                     diagnostic_name_, page_table_base, process_context_address));
      return amdgpu::VmAccessOutcome::Faulted;
    }
  } else if (const auto *invalidate = std::get_if<MesInvalidateTlbs>(&operation)) {
    const auto address_space = address_spaces_.find(invalidate->pasid);
    if (address_space == address_spaces_.end() ||
        !gpu_vm_.invalidate(address_space->second.handle)) {
      util::Logger::warn(
          std::format("{}: cannot invalidate PASID {}", diagnostic_name_, invalidate->pasid));
      return amdgpu::VmAccessOutcome::Faulted;
    }
  }
  return amdgpu::VmAccessOutcome::Complete;
}

amdgpu::VmAccessOutcome MesEngine::publish_mes_frame(PendingMesFrame &pending) {
  if (pending.phase_ == MesFramePhase::Semantic) {
    return amdgpu::VmAccessOutcome::Malformed;
  }
  if (pending.phase_ == MesFramePhase::Terminal) {
    return pending.terminal_outcome_;
  }

  const auto publish = [&pending](uint64_t address, auto value) {
    const auto bytes = std::bit_cast<std::array<std::byte, sizeof(value)>>(value);
    const VmAccessOutcome outcome = pending.access_.write(address, bytes);
    if (outcome != VmAccessOutcome::Complete && outcome != VmAccessOutcome::Unavailable) {
      pending.phase_ = MesFramePhase::Terminal;
      pending.terminal_outcome_ = outcome;
    }
    return outcome;
  };

  // A replacement can roll back until commit_queue succeeds. Dispatch once
  // after commit, even if publication of the MES completion has to retry.
  if (pending.queue_resume_) {
    const QueueResume &resume = *pending.queue_resume_;
    if (!queue_registry_.submit_producer(resume.handle, resume.producer)) {
      pending.phase_ = MesFramePhase::Terminal;
      pending.terminal_outcome_ = VmAccessOutcome::Faulted;
      return pending.terminal_outcome_;
    }
    pending.queue_resume_.reset();
  }
  // The ADD_QUEUE completion does not say that the queue admits no packet.
  if (pending.queue_exception_) {
    interrupt_sink_.report_queue_exception(pending.queue_exception_->process_id,
                                           pending.queue_exception_->doorbell_offset,
                                           kAqlQueueWaveAbort);
    pending.queue_exception_.reset();
  }
  if (pending.aql_error_) {
    const VmAccessOutcome outcome =
        publish(pending.aql_error_->mqd_address + protocol_.compute_error_offset,
                pending.aql_error_->error);
    if (outcome != VmAccessOutcome::Complete) {
      return outcome;
    }
    pending.aql_error_.reset();
  }
  if (pending.sdma_save_) {
    SdmaQueueSave &save = *pending.sdma_save_;
    // A failed COPY may retire before its separate completion packet. Make
    // the stop visible before publishing a cursor that skips the failed COPY.
    if (save.context_switch_status) {
      const VmAccessOutcome outcome =
          publish(save.mqd_address + protocol_.sdma_status_offset, *save.context_switch_status);
      if (outcome != VmAccessOutcome::Complete) {
        return outcome;
      }
      save.context_switch_status.reset();
    }
    const VmAccessOutcome outcome =
        publish(save.mqd_address + protocol_.sdma_cursor_offset, save.cursor);
    if (outcome != VmAccessOutcome::Complete) {
      return outcome;
    }
    pending.sdma_save_.reset();
  }
  if (pending.phase_ == MesFramePhase::Completion) {
    const VmAccessOutcome outcome = publish(pending.completion_address_, pending.completion_value_);
    if (outcome != VmAccessOutcome::Complete) {
      return outcome;
    }
    pending.phase_ = MesFramePhase::ReadPointer;
  }

  return publish(pending.queue_.read_pointer_address, pending.next_read_pointer_);
}

bool MesEngine::same_source(const PendingMesFrame &pending,
                            const MesDoorbellContext &context) const {
  return pending.source_identity_ != 0 && pending.source_identity_ == context.source_identity() &&
         pending.source_generation_ == context.source_generation();
}

DoorbellDisposition MesEngine::process_mes_queue(Queue queue, uint64_t write_pointer,
                                                 const MesDoorbellContext &context) {
  const uint64_t ring_dwords = queue.ring_dwords;
  const uint64_t ring_bytes = ring_dwords * sizeof(uint32_t);
  if (!queue.active || queue.ring_base == 0 || queue.read_pointer_address == 0 ||
      ring_dwords == 0 || write_pointer < protocol_.frame_dwords) {
    return DoorbellDisposition::Faulted;
  }

  uint64_t read_pointer = 0;
  std::optional<amdgpu::GpuVmAccess> access;
  const std::unordered_map<uint64_t, PendingMesFrame>::iterator pending_frame =
      pending_mes_frames_.find(queue.doorbell_offset);
  if (pending_frame != pending_mes_frames_.end()) {
    PendingMesFrame &pending = pending_frame->second;
    if (pending.phase_ == MesFramePhase::Terminal) {
      return DoorbellDisposition::Faulted;
    }
    if (!same_source(pending, context)) {
      pending.phase_ = MesFramePhase::Terminal;
      pending.terminal_outcome_ = amdgpu::VmAccessOutcome::Malformed;
      return DoorbellDisposition::Faulted;
    }
    if (pending.queue_.ring_base != queue.ring_base ||
        pending.queue_.read_pointer_address != queue.read_pointer_address ||
        pending.queue_.ring_dwords != queue.ring_dwords ||
        pending.next_read_pointer_ > write_pointer) {
      util::Logger::warn(
          std::format("{}: MES queue {:#x} changed while frame {} awaited publication",
                      diagnostic_name_, queue.doorbell_offset, pending.frame_read_pointer_));
      pending.phase_ = MesFramePhase::Terminal;
      pending.terminal_outcome_ = amdgpu::VmAccessOutcome::Malformed;
      return DoorbellDisposition::Faulted;
    }
    const amdgpu::VmAccessOutcome outcome = publish_mes_frame(pending);
    if (outcome == amdgpu::VmAccessOutcome::Unavailable) {
      return DoorbellDisposition::Retry;
    }
    if (outcome != amdgpu::VmAccessOutcome::Complete) {
      return DoorbellDisposition::Faulted;
    }
    read_pointer = pending.next_read_pointer_;
    pending_mes_frames_.erase(pending_frame);
  } else {
    const amdgpu::AddressSpaceHandle gart = gpu_vm_.gart_address_space();
    access = gpu_vm_.snapshot_pinned(gart);
    if (!access) {
      return DoorbellDisposition::Faulted;
    }
    std::array<std::byte, sizeof(uint64_t)> raw_read_pointer{};
    const amdgpu::VmAccessOutcome outcome =
        access->read(queue.read_pointer_address, raw_read_pointer);
    if (outcome != amdgpu::VmAccessOutcome::Complete) {
      util::Logger::warn(std::format("{}: cannot read the MES queue read pointer at {:#x}",
                                     diagnostic_name_, queue.read_pointer_address));
      return outcome == amdgpu::VmAccessOutcome::Unavailable ? DoorbellDisposition::Retry
                                                             : DoorbellDisposition::Faulted;
    }
    read_pointer = std::bit_cast<uint64_t>(raw_read_pointer);
  }

  const uint64_t pending = write_pointer - read_pointer;
  if (pending > ring_dwords || (pending % protocol_.frame_dwords) != 0) {
    util::Logger::warn(std::format("{}: MES doorbell moved from {} to {} dwords in a {}-dword ring",
                                   diagnostic_name_, read_pointer, write_pointer, ring_dwords));
    return DoorbellDisposition::Faulted;
  }

  if (read_pointer != write_pointer && !access) {
    access = gpu_vm_.snapshot_pinned(gpu_vm_.gart_address_space());
    if (!access) {
      return DoorbellDisposition::Faulted;
    }
  }

  while (read_pointer != write_pointer) {
    const uint64_t ring_offset = (read_pointer % ring_dwords) * sizeof(uint32_t);
    const MesFrameResult frame =
        protocol_.read_frame(*access, queue.ring_base, ring_bytes, ring_offset);
    if (const auto *outcome = std::get_if<VmAccessOutcome>(&frame)) {
      util::Logger::warn(std::format("{}: cannot read a MES frame at {:#x}", diagnostic_name_,
                                     queue.ring_base + ring_offset));
      return *outcome == VmAccessOutcome::Unavailable ? DoorbellDisposition::Retry
                                                      : DoorbellDisposition::Faulted;
    }
    if (const auto *error = std::get_if<MesDecodeError>(&frame)) {
      if (error->unsupported_queue_type) {
        reap_orphaned_address_spaces();
      }
      util::Logger::warn(std::format("{}: {} at MES ring address {:#x}", diagnostic_name_,
                                     error->message, queue.ring_base + ring_offset));
      return DoorbellDisposition::Faulted;
    }
    const auto &command = std::get<MesCommand>(frame);
    PendingMesFrame pending_frame(queue, *access, read_pointer,
                                  read_pointer + protocol_.frame_dwords, command.completion_address,
                                  command.completion_value, context.source_identity(),
                                  context.source_generation());
    auto [pending_it, inserted] =
        pending_mes_frames_.try_emplace(queue.doorbell_offset, std::move(pending_frame));
    if (!inserted) {
      return DoorbellDisposition::Faulted;
    }

    const amdgpu::VmAccessOutcome semantic =
        execute_mes_semantic(command.operation, context, pending_it->second);
    if (semantic == amdgpu::VmAccessOutcome::Unavailable) {
      // Retryable semantic dependencies either precede any state change (for
      // example, an unavailable ADD_QUEUE MQD) or preserve the prior queue
      // generation until its committed consumer progress has been published.
      pending_mes_frames_.erase(pending_it);
      return DoorbellDisposition::Retry;
    }
    if (semantic != amdgpu::VmAccessOutcome::Complete) {
      // Semantic helpers either commit completely or roll back before reporting
      // failure. Leave a rejected frame unretired so the guest may correct it;
      // only a failure after a successful semantic commit is terminalized.
      pending_mes_frames_.erase(pending_it);
      return DoorbellDisposition::Faulted;
    }
    pending_it->second.phase_ = MesFramePhase::Completion;
    const amdgpu::VmAccessOutcome publication = publish_mes_frame(pending_it->second);
    if (publication == amdgpu::VmAccessOutcome::Unavailable) {
      return DoorbellDisposition::Retry;
    }
    if (publication != amdgpu::VmAccessOutcome::Complete) {
      return DoorbellDisposition::Faulted;
    }

    read_pointer = pending_it->second.next_read_pointer_;
    pending_mes_frames_.erase(pending_it);
  }

  callbacks_.publish_queue_pointers(read_pointer, write_pointer);
  return DoorbellDisposition::Complete;
}

DoorbellDisposition MesEngine::notify_doorbell(uint64_t byte_offset, uint64_t write_pointer,
                                               const std::optional<ComputeHqd> &direct_queue,
                                               const MesDoorbellContext &context) {
  if (!frontend_attached_) {
    return DoorbellDisposition::Faulted;
  }
  util::Logger::cp([&](auto &os) {
    os << std::format("{}: doorbell {:#x} <- {}", diagnostic_name_, byte_offset, write_pointer);
  });
  const std::vector<Queue>::iterator mapped =
      std::ranges::find(mapped_queues_, byte_offset, &Queue::doorbell_offset);
  if (mapped != mapped_queues_.end()) {
    if (mapped->queue_handle) {
      const amdgpu::QueueSubmissionResult result =
          queue_registry_.submit_producer(mapped->queue_handle, write_pointer);
      if (!result.found) {
        return DoorbellDisposition::Faulted;
      }
      return doorbell_disposition(result.status);
    }
    return process_queue(*mapped, write_pointer, context);
  }
  if (direct_queue && direct_queue->doorbell_offset == byte_offset) {
    return process_queue(kernel_queue(*direct_queue), write_pointer, context);
  }
  return DoorbellDisposition::Ignored;
}

} // namespace rocjitsu::amdgpu
