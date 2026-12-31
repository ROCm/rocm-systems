// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/compute_queue_binding_factory.h"

#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/xcd.h"

#include "rocjitsu/base/rj_compiler.h"
RJ_DIAGNOSTIC_PUSH
RJ_DIAGNOSTIC_IGNORE_PEDANTIC
#include "hsa/amd_hsa_queue.h"
RJ_DIAGNOSTIC_POP

#include <cstddef>
#include <memory>
#include <utility>
namespace rocjitsu::amdgpu {
namespace {

class ComputeQueueBinding final : public QueueBinding {
public:
  ComputeQueueBinding(CommandProcessor &command_processor, uint64_t registration_id,
                      QueuePacketFormat format, uint64_t ring_base, uint32_t ring_size,
                      std::span<Xcd *const> xcds)
      : command_processor_(command_processor), registration_id_(registration_id), format_(format),
        ring_base_(ring_base), ring_size_(ring_size), xcds_(xcds) {}

  ~ComputeQueueBinding() override {
    if (registration_id_) {
      (void)command_processor_.unregister_queue_registration(registration_id_);
    }
  }

  QueuePrepareCloseStatus prepare_close() noexcept override {
    return prepare_close(QueueCloseMode::Graceful);
  }

  QueuePrepareCloseStatus
  prepare_preempt_close(QueuePreemptionState &preemption) noexcept override {
    return prepare_close(QueueCloseMode::Preempt, &preemption);
  }

  QueuePrepareCloseStatus prepare_destroy_close() noexcept override {
    return prepare_close(QueueCloseMode::Destroy);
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

  QueueCuSelectionStatus set_cu_mask(const QueueCuMask &mask) override {
    if (xcds_.empty()) {
      return QueueCuSelectionStatus::Unsupported;
    }
    QueueCuSelection selected(std::in_place);
    const size_t count = std::min<size_t>(mask.words.size() * 32, mask.active_cus);
    const auto enabled = [&mask](size_t index) {
      return (mask.words[index / 32] & (1u << (index % 32))) != 0;
    };
    const uint32_t step = mask.paired ? 2 : 1;
    size_t bit = 0;
    // KFD interleaves XCC, SE and SH before advancing the CU index.
    // On RDNA the two sibling CUs of a WGP stay adjacent.
    for (uint32_t cu = 0; uint64_t{cu} + step <= mask.cus_per_array && bit < count; cu += step) {
      for (uint32_t sh = 0; sh < mask.arrays_per_engine; ++sh) {
        for (uint32_t se = 0; se < mask.shader_engines; ++se) {
          for (auto *xcd : xcds_) {
            if (se >= xcd->num_shader_engines()) {
              continue;
            }
            auto *shader = xcd->shader_engine(se);
            const uint32_t local = sh * mask.cus_per_array + cu;
            if (local + step > shader->num_compute_units()) {
              continue;
            }
            if (bit < count && enabled(bit)) {
              for (uint32_t half = 0; half < step; ++half) {
                selected->push_back(shader->compute_unit(local + half));
              }
            }
            bit += step;
          }
        }
      }
    }
    // An explicit WGP may follow a standalone CU. Adjacent logical mask
    // bits can then straddle two physical LDS pairs.
    if (mask.paired) {
      bool has_pairs = false;
      bool selects_pair = false;
      for (auto *xcd : xcds_) {
        for (auto *se : xcd->shader_engines()) {
          const auto pairs = se->spi().wgp_selection(*selected);
          if (pairs.splits_pair) {
            return QueueCuSelectionStatus::Invalid;
          }
          has_pairs |= pairs.has_pairs;
          selects_pair |= pairs.selects_pair;
        }
      }
      // Only an all-zero active mask may pause the queue. Even with a
      // selected pair, reject bits for trailing CUs skipped by the traversal.
      for (size_t i = has_pairs && !selects_pair ? 0 : bit; i < count; ++i) {
        if (enabled(i)) {
          return QueueCuSelectionStatus::Invalid;
        }
      }
    }
    return command_processor_.set_registered_queue_cu_selection(registration_id_, selected);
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
  QueuePrepareCloseStatus prepare_close(QueueCloseMode mode,
                                        QueuePreemptionState *preemption = nullptr) noexcept {
    if (registration_id_ == 0) {
      return QueuePrepareCloseStatus::Ready;
    }
    const QueuePrepareCloseStatus status =
        command_processor_.prepare_close_queue_registration(registration_id_, mode, preemption);
    if (status == QueuePrepareCloseStatus::Ready) {
      registration_id_ = 0;
    }
    return status;
  }

  CommandProcessor &command_processor_;
  uint64_t registration_id_ = 0;
  QueuePacketFormat format_;
  uint64_t ring_base_;
  uint32_t ring_size_;
  std::span<Xcd *const> xcds_;
};

class ComputeQueueBindingFactory final : public QueueBindingFactory {
public:
  explicit ComputeQueueBindingFactory(CommandProcessor &command_processor,
                                      Pm4PacketCallbacks callbacks, std::span<Xcd *const> xcds)
      : command_processor_(command_processor), callbacks_(std::move(callbacks)), xcds_(xcds) {}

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
        .initially_faulted = request.initially_terminal,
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
                  request.ring.base_address, request.ring.size_bytes, xcds_)};
    }();
  }

private:
  CommandProcessor &command_processor_;
  Pm4PacketCallbacks callbacks_;
  std::span<Xcd *const> xcds_;
};

} // namespace

std::shared_ptr<QueueBindingFactory>
make_compute_queue_binding_factory(CommandProcessor &command_processor,
                                   Pm4PacketCallbacks callbacks, std::span<Xcd *const> xcds) {
  return std::make_shared<ComputeQueueBindingFactory>(command_processor, std::move(callbacks),
                                                      xcds);
}

std::optional<QueueRegistrationRequest>
ComputeQueueBindingProvider::make_compute_request(uint32_t ordinal, QueuePacketFormat format,
                                                  QueueRingLayout ring,
                                                  Pm4PacketCallbacks callbacks) {
  const bool aql = format == QueuePacketFormat::Aql;
  if ((!aql && format != QueuePacketFormat::Pm4) ||
      (aql && ring.producer_pointer_address < offsetof(amd_queue_t, write_dispatch_id))) {
    return std::nullopt;
  }
  std::optional<ComputeQueueBindingPlan> plan =
      make_compute_plan(ordinal, format, std::move(callbacks));
  if (!plan || !plan->factory) {
    return std::nullopt;
  }
  return QueueRegistrationRequest{
      .identity = {},
      .ring = ring,
      .doorbell = {},
      .binding_factory = std::move(plan->factory),
      .abi = aql ? QueueAbi::KfdAql : QueueAbi::Generic,
      .queue_descriptor_address =
          aql ? ring.producer_pointer_address - offsetof(amd_queue_t, write_dispatch_id) : 0,
      .xcd_fanout = plan->xcd_fanout,
      .type = QueueType::Compute,
      .packet_format = format,
  };
}

} // namespace rocjitsu::amdgpu
