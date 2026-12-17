// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/sdma_queue_binding_factory.h"

#include "rocjitsu/vm/amdgpu/device_cache_coherence.h"
#include "rocjitsu/vm/amdgpu/sdma_queue_scheduler.h"
#include "util/diagnostic.h"
#include "util/log.h"

#include <chrono>
#include <format>
#include <utility>

namespace rocjitsu::amdgpu {
namespace {

class SdmaQueueBinding final : public QueueBinding {
public:
  SdmaQueueBinding(SdmaQueueScheduler &scheduler, SdmaQueueScheduler::Handle handle)
      : scheduler_(scheduler), handle_(handle) {}

  ~SdmaQueueBinding() override {
    if (handle_) {
      (void)scheduler_.detach(handle_);
    }
  }

  QueuePrepareCloseStatus prepare_close() noexcept override {
    return prepare_detach(QueueCloseMode::Graceful);
  }

  QueuePrepareCloseStatus
  prepare_preempt_close(QueuePreemptionState &preemption) noexcept override {
    // MES saves the cursor and terminal state before it restores the queue.
    return prepare_detach(QueueCloseMode::Preempt, &preemption);
  }

  QueuePrepareCloseStatus prepare_destroy_close() noexcept override {
    return prepare_detach(QueueCloseMode::Destroy);
  }

  QueueReconfigureStatus reconfigure(const QueueReconfigureRequest &request) override {
    return handle_ ? scheduler_.update(handle_, request.ring_base_address, request.ring_size_bytes,
                                       request.scheduling_percentage)
                   : QueueReconfigureStatus::Stale;
  }

  // KFD validates the logical mask. An SDMA MQD has no CU enables to program.
  QueueCuSelectionStatus set_cu_mask(const QueueCuMask &) override {
    return QueueCuSelectionStatus::Applied;
  }

  QueueSubmissionStatus submit_producer(uint64_t producer_cursor) override {
    return handle_ ? scheduler_.notify(handle_, producer_cursor) : QueueSubmissionStatus::Faulted;
  }

private:
  QueuePrepareCloseStatus prepare_detach(QueueCloseMode mode,
                                         QueuePreemptionState *preemption = nullptr) noexcept {
    if (!handle_) {
      return QueuePrepareCloseStatus::Ready;
    }
    const QueuePrepareCloseStatus status = scheduler_.prepare_detach(handle_, mode, preemption);
    if (status == QueuePrepareCloseStatus::Ready) {
      handle_ = {};
    }
    return status;
  }

  SdmaQueueScheduler &scheduler_;
  SdmaQueueScheduler::Handle handle_;
};

} // namespace

SdmaQueueBindingFactory::SdmaQueueBindingFactory(
    SdmaQueueScheduler &scheduler, SdmaCallbackFactory callback_factory,
    SdmaProgressObserverFactory progress_observer_factory)
    : scheduler_(&scheduler), callback_factory_(std::move(callback_factory)),
      progress_observer_factory_(std::move(progress_observer_factory)) {}

QueueBindingCreateResult
SdmaQueueBindingFactory::create_binding(const QueueRegistrationRequest &request) {
  if (request.type != QueueType::Sdma || request.packet_format != QueuePacketFormat::Sdma) {
    return {};
  }
  // The SDMA scheduler can observe a host pointer or an explicit frontend
  // notification. It does not read a producer cursor through GPU VM, so
  // accepting VmPolled here would create a queue that never notices guest
  // progress unless an unrelated explicit submission happens to arrive.
  if (request.doorbell.mode == QueueDoorbellMode::VmPolled) {
    return {};
  }
  SdmaRingConfig ring = {.address_space = request.identity.address_space,
                         .ring_base = request.ring.base_address,
                         .ring_bytes = request.ring.size_bytes,
                         .read_pointer_address = request.ring.consumer_pointer_address,
                         .initial_cursor = request.initial_consumer_cursor,
                         .pending_conditional_bytes = request.pending_conditional_bytes};
  if (!valid_sdma_ring_config(ring)) {
    return {};
  }
  const SdmaQueueContext context{.process_id = request.identity.process_id,
                                 .queue_id = request.identity.queue_id,
                                 .engine_id = request.engine_id};
  SdmaPacketCallbacks callbacks =
      callback_factory_ ? callback_factory_(context) : SdmaPacketCallbacks{};
  if (!callbacks.deliver_interrupt) {
    callbacks.deliver_interrupt = [interrupt_sink = request.identity.interrupt_sink,
                                   process_id = request.identity.process_id](uint32_t event_id) {
      interrupt_sink.deliver(process_id, event_id);
      return VmAccessOutcome::Complete;
    };
  }
  if (!callbacks.acquire_cache_maintenance) {
    callbacks.acquire_cache_maintenance = [coherence = scheduler_->cache_coherence(),
                                           context](SdmaCacheOperation operation) {
      auto report = [context](std::string_view message) {
        util::Logger::warn(
            std::format("SDMA{} queue {}:{} stopped after cache maintenance failure: {}",
                        context.engine_id, context.process_id, context.queue_id, message));
      };
      auto acquired =
          coherence->acquire_cache_maintenance(operation, util::DiagnosticEmitter(report));
      if (acquired.failed()) {
        return util::FailureOr<CacheMaintenanceResult>(util::Result::failure());
      }
      return util::FailureOr<CacheMaintenanceResult>(
          CacheMaintenanceResult{.lease = std::move(acquired.value())});
    };
  }
  if (!callbacks.timestamp) {
    callbacks.timestamp = [] {
      const std::chrono::steady_clock::duration now =
          std::chrono::steady_clock::now().time_since_epoch();
      return static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
    };
  }
  SdmaQueueProgressObserver progress_observer = progress_observer_factory_
                                                    ? progress_observer_factory_(context)
                                                    : SdmaQueueProgressObserver{};
  const SdmaQueueScheduler::Handle handle =
      scheduler_->attach({.ring = std::move(ring),
                          .context = context,
                          .producer_pointer_address = request.ring.producer_pointer_address,
                          .doorbell_offset = request.doorbell.offset,
                          .doorbell_base = request.doorbell.host_base,
                          .last_doorbell = request.doorbell.last_value,
                          .host_accessible = request.doorbell.mode == QueueDoorbellMode::HostPolled,
                          .initially_terminal = request.initially_terminal,
                          .restart_waits_on_preempt =
                              request.identity.process_identity_kind == ProcessIdentityKind::Vmid},
                         std::move(callbacks), std::move(progress_observer));
  if (!handle) {
    return {};
  }
  // Once attached, allocation failure must not strand a live scheduler slot.
  return [&]() noexcept -> QueueBindingCreateResult {
    return {.status = QueueBindingCreateStatus::Bound,
            .binding = std::make_unique<SdmaQueueBinding>(*scheduler_, handle)};
  }();
}

std::shared_ptr<SdmaQueueBindingFactory>
make_sdma_queue_binding_factory(SdmaQueueScheduler &scheduler,
                                SdmaCallbackFactory callback_factory) {
  return std::make_shared<SdmaQueueBindingFactory>(scheduler, std::move(callback_factory));
}

} // namespace rocjitsu::amdgpu
