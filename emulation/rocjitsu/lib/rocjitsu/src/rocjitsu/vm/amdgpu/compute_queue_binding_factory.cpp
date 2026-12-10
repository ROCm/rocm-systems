// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/compute_queue_binding_factory.h"

#include "rocjitsu/vm/amdgpu/command_processor.h"

#include <memory>
#include <utility>
namespace rocjitsu::amdgpu {
namespace {

class ComputeQueueBinding final : public QueueBinding {
public:
  ComputeQueueBinding(CommandProcessor &command_processor, uint64_t registration_id,
                      QueuePacketFormat format, uint64_t ring_base, uint32_t ring_size)
      : command_processor_(command_processor), registration_id_(registration_id), format_(format),
        ring_base_(ring_base), ring_size_(ring_size) {}

  ~ComputeQueueBinding() override {
    if (registration_id_) {
      (void)command_processor_.unregister_queue_registration(registration_id_);
    }
  }

  QueuePrepareCloseStatus prepare_close() noexcept override {
    if (registration_id_ == 0) {
      return QueuePrepareCloseStatus::Ready;
    }
    const QueuePrepareCloseStatus status =
        command_processor_.prepare_unregister_queue_registration(registration_id_);
    if (status == QueuePrepareCloseStatus::Ready) {
      registration_id_ = 0;
    }
    return status;
  }

  QueuePrepareCloseStatus prepare_preempt_close(QueuePreemptionState &) noexcept override {
    if (registration_id_ == 0) {
      return QueuePrepareCloseStatus::Ready;
    }
    const QueuePrepareCloseStatus status =
        command_processor_.prepare_preempt_queue_registration(registration_id_);
    if (status == QueuePrepareCloseStatus::Ready) {
      registration_id_ = 0;
    }
    return status;
  }

  QueueReconfigureStatus reconfigure(const QueueReconfigureRequest &request) override {
    if (format_ == QueuePacketFormat::Pm4) {
      return command_processor_.update_pm4_queue_registration(registration_id_, request);
    }
    QueueReconfigureRequest effective = request;
    if (!request.scheduling_percentage) {
      effective.ring_base_address = ring_base_;
      effective.ring_size_bytes = ring_size_;
    }
    const QueueReconfigureStatus status =
        command_processor_.reconfigure_queue_registration(registration_id_, effective);
    if (status == QueueReconfigureStatus::Applied) {
      ring_base_ = effective.ring_base_address;
      ring_size_ = effective.ring_size_bytes;
    }
    return status;
  }

  QueueSubmissionStatus submit_producer(uint64_t producer_cursor) override {
    if (!registration_id_) {
      return QueueSubmissionStatus::Faulted;
    }
    if (format_ == QueuePacketFormat::Pm4) {
      return command_processor_.notify_pm4_queue_doorbell(registration_id_, producer_cursor);
    }
    command_processor_.notify_queue_doorbell(registration_id_, producer_cursor);
    return QueueSubmissionStatus::Accepted;
  }

private:
  CommandProcessor &command_processor_;
  uint64_t registration_id_ = 0;
  QueuePacketFormat format_;
  uint64_t ring_base_;
  uint32_t ring_size_;
};

class ComputeQueueBindingFactory final : public QueueBindingFactory {
public:
  explicit ComputeQueueBindingFactory(CommandProcessor &command_processor,
                                      Pm4PacketCallbacks callbacks)
      : command_processor_(command_processor), callbacks_(std::move(callbacks)) {}

  QueueBindingCreateResult create_binding(const QueueRegistrationRequest &request) override {
    if (request.type != QueueType::Compute || (request.packet_format != QueuePacketFormat::Aql &&
                                               request.packet_format != QueuePacketFormat::Pm4)) {
      return {};
    }
    const uint64_t registration_id = command_processor_.register_queue({
        .address_space = request.identity.address_space,
        .interrupt_sink = request.identity.interrupt_sink,
        .process_id = request.identity.process_id,
        .process_identity_kind = request.identity.process_identity_kind,
        .queue_id = request.identity.queue_id,
        .ring_base_va = request.ring.base_address,
        .ring_size = request.ring.size_bytes,
        .read_ptr_va = request.ring.consumer_pointer_address,
        .write_ptr_va = request.ring.producer_pointer_address,
        .doorbell_offset = request.doorbell.offset,
        .doorbell_base = request.doorbell.host_base,
        .doorbell_va = request.doorbell.address,
        .last_doorbell = request.doorbell.last_value,
        .doorbell_mode = request.doorbell.mode,
        .uses_kfd_queue_abi = request.abi == QueueAbi::KfdAql,
        .queue_desc_va = request.queue_descriptor_address,
        .exception_status_va = request.exception_status_address,
        .exception_event_id = request.exception_event_id,
        .exception_event_sink = request.exception_event_sink,
        .xcd_fanout = request.xcd_fanout,
        .packet_format = request.packet_format,
        .initial_consumer_cursor = request.initial_consumer_cursor,
        .packet_callbacks = callbacks_,
        .scheduling_percentage = request.scheduling_percentage,
    });
    if (registration_id == 0) {
      return {};
    }
    // The processor attachment is live. A failed ownership allocation must not
    // reach a recovering frontend without a binding that owns that attachment.
    return [&]() noexcept -> QueueBindingCreateResult {
      return {.status = QueueBindingCreateStatus::Bound,
              .binding = std::make_unique<ComputeQueueBinding>(
                  command_processor_, registration_id, request.packet_format,
                  request.ring.base_address, request.ring.size_bytes)};
    }();
  }

private:
  CommandProcessor &command_processor_;
  Pm4PacketCallbacks callbacks_;
};

} // namespace

std::shared_ptr<QueueBindingFactory>
make_compute_queue_binding_factory(CommandProcessor &command_processor,
                                   Pm4PacketCallbacks callbacks) {
  return std::make_shared<ComputeQueueBindingFactory>(command_processor, std::move(callbacks));
}

} // namespace rocjitsu::amdgpu
