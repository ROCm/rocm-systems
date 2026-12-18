// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/sdma_ring_consumer.h"

#include "rocjitsu/vm/amdgpu/gpu_queue_registry.h"
#include "util/log.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <format>
#include <limits>
#include <span>
#include <utility>

namespace rocjitsu::amdgpu {
namespace {

SdmaRingStatus map(VmAccessOutcome outcome) {
  switch (outcome) {
  case VmAccessOutcome::Complete:
    return SdmaRingStatus::Idle;
  case VmAccessOutcome::Unavailable:
    return SdmaRingStatus::Blocked;
  case VmAccessOutcome::Faulted:
    return SdmaRingStatus::Faulted;
  case VmAccessOutcome::Malformed:
    return SdmaRingStatus::Malformed;
  case VmAccessOutcome::Revoked:
    return SdmaRingStatus::Faulted;
  }
  return SdmaRingStatus::Malformed;
}

SdmaRingStatus map(PacketProcessStatus status) {
  switch (status) {
  case PacketProcessStatus::Complete:
    return SdmaRingStatus::Idle;
  case PacketProcessStatus::NeedInput:
  case PacketProcessStatus::Blocked:
    return SdmaRingStatus::Blocked;
  case PacketProcessStatus::Faulted:
    return SdmaRingStatus::Faulted;
  case PacketProcessStatus::Malformed:
  case PacketProcessStatus::Unsupported:
    return SdmaRingStatus::Malformed;
  }
  return SdmaRingStatus::Malformed;
}

} // namespace

SdmaRingConsumer::SdmaRingConsumer(GpuVm &gpu_vm, SdmaRingConfig config,
                                   SdmaPacketProcessor packet_processor)
    : gpu_vm_(&gpu_vm), config_(std::move(config)),
      ring_reader_(config_.ring_base, config_.ring_bytes),
      cursor_journal_(config_.read_pointer_address, config_.initial_cursor),
      packet_processor_(std::move(packet_processor)),
      pending_conditional_bytes_(config_.pending_conditional_bytes) {}

SdmaRingConsumer::SdmaRingConsumer(GpuVm &gpu_vm, SdmaRingConfig config, SdmaPacketDialect dialect,
                                   SdmaPacketCallbacks callbacks)
    : gpu_vm_(&gpu_vm), config_(std::move(config)),
      ring_reader_(config_.ring_base, config_.ring_bytes),
      cursor_journal_(config_.read_pointer_address, config_.initial_cursor),
      ingress_handler_(callbacks.admit_memory_ingress), stop_(callbacks.ring_stop),
      packet_processor_(dialect, std::move(callbacks)),
      pending_conditional_bytes_(config_.pending_conditional_bytes) {}

bool valid_sdma_ring_config(const SdmaRingConfig &config) {
  return config.address_space && config.ring_bytes != 0 &&
         (config.ring_base % sizeof(uint32_t)) == 0 &&
         (config.ring_bytes % sizeof(uint32_t)) == 0 && config.read_pointer_address != 0 &&
         (config.read_pointer_address % sizeof(uint64_t)) == 0 &&
         config.ring_base <= std::numeric_limits<uint64_t>::max() - (config.ring_bytes - 1) &&
         (!config.initial_cursor || (*config.initial_cursor % sizeof(uint32_t)) == 0) &&
         (config.pending_conditional_bytes == 0 ||
          (config.initial_cursor && config.pending_conditional_bytes <= config.ring_bytes &&
           config.pending_conditional_bytes % sizeof(uint32_t) == 0));
}

SdmaRingConsumer::~SdmaRingConsumer() = default;
SdmaRingConsumer::SdmaRingConsumer(SdmaRingConsumer &&) noexcept = default;

SdmaRingStatus SdmaRingConsumer::latch(SdmaRingStatus outcome,
                                       std::optional<uint32_t> malformed_header) {
  if (outcome == SdmaRingStatus::Faulted || outcome == SdmaRingStatus::Malformed) {
    if (!terminal_) {
      if (cursor() == 0) {
        faulted_first_packet_bytes_ = packet_words_.size() * sizeof(uint32_t);
      }
      if (malformed_header) {
        const uint32_t header = *malformed_header;
        util::Logger::warn(std::format("malformed SDMA packet (root or indirect): "
                                       "ring={:#x} root_cursor={:#x} "
                                       "header={:#010x} opcode={} sub-opcode={}",
                                       config_.ring_base, packet_start_cursor_, header,
                                       header & 0xffu, (header >> 8) & 0xffu));
      } else {
        util::Logger::warn(std::format("{} SDMA ring: ring={:#x} cursor={:#x}",
                                       outcome == SdmaRingStatus::Faulted ? "faulted" : "malformed",
                                       config_.ring_base, cursor()));
      }
    }
    terminal_ = outcome;
    if (!cursor_journal_.publication_pending()) {
      clear_in_flight();
    }
  }
  return outcome;
}

SdmaRingStatus SdmaRingConsumer::initialize_cursor() {
  MemoryIngressAdmission admitted =
      admit_control(config_.read_pointer_address, sizeof(uint64_t), VmAccessKind::Read);
  if (admitted.outcome != VmAccessOutcome::Complete) {
    return map(admitted.outcome);
  }
  const VmAccessOutcome outcome = cursor_journal_.initialize(*access_);
  if (outcome != VmAccessOutcome::Complete) {
    return map(outcome);
  }
  if ((cursor_journal_.cursor() % sizeof(uint32_t)) != 0) {
    return SdmaRingStatus::Malformed;
  }
  return SdmaRingStatus::Idle;
}

SdmaRingStatus SdmaRingConsumer::ensure_packet_bytes(uint64_t producer,
                                                     std::size_t required_bytes) {
  if (required_bytes == 0 || (required_bytes % sizeof(uint32_t)) != 0 ||
      required_bytes > config_.ring_bytes || producer < cursor() ||
      required_bytes > producer - cursor()) {
    return SdmaRingStatus::Malformed;
  }
  if (required_bytes < packet_bytes_.size()) {
    return SdmaRingStatus::Malformed;
  }

  if (packet_bytes_.empty()) {
    packet_start_cursor_ = cursor();
  }
  packet_bytes_.resize(required_bytes);
  VmTransferIngress ingress;
  if (ingress_handler_) {
    ingress = [this](uint64_t address, std::size_t size, VmAccessKind access) {
      return admit_control(address, size, access);
    };
  }
  const VmAccessOutcome outcome =
      ring_reader_.read(*access_, cursor(), packet_bytes_, packet_fetch_progress_, ingress);
  if (outcome != VmAccessOutcome::Complete) {
    // A header probe can request more bytes before executing the command.
    // A failed fetch of those bytes leaves the whole packet retryable.
    packet_words_.clear();
    return map(outcome);
  }

  packet_words_.resize(packet_bytes_.size() / sizeof(uint32_t));
  std::memcpy(packet_words_.data(), packet_bytes_.data(), packet_bytes_.size());
  return SdmaRingStatus::Idle;
}

SdmaRingStatus SdmaRingConsumer::publish_cursor() {
  MemoryIngressAdmission admitted =
      admit_control(config_.read_pointer_address, sizeof(uint64_t), VmAccessKind::Write);
  if (admitted.outcome != VmAccessOutcome::Complete) {
    return map(admitted.outcome);
  }
  return map(cursor_journal_.publish());
}

MemoryIngressAdmission SdmaRingConsumer::admit_control(uint64_t address, std::size_t size,
                                                       VmAccessKind access) const {
  if (!ingress_handler_) {
    return {};
  }
  const std::array spans{MemoryIngressSpan{address, size, access}};
  return ingress_handler_(*access_, spans);
}

void SdmaRingConsumer::clear_packet() {
  packet_processor_.reset(continuation_);
  packet_bytes_.clear();
  packet_fetch_progress_ = {};
  packet_words_.clear();
  packet_start_cursor_ = 0;
  pending_conditional_bytes_ = 0;
  terminal_after_publication_.reset();
  terminal_packet_header_.reset();
}

void SdmaRingConsumer::clear_in_flight() {
  clear_packet();
  access_.reset();
}

SdmaRingStatus SdmaRingConsumer::service(uint64_t producer, std::size_t packet_budget,
                                         const std::atomic<bool> *pause_at_boundary) {
  const auto pause_requested = [&] {
    return pause_at_boundary && pause_at_boundary->load(std::memory_order_relaxed);
  };
  // Retirement keeps already committed effects but never retries a pending
  // packet or RPTR writeback. Force-close releases the retained state.
  if (stop_.stop_requested()) {
    return SdmaRingStatus::Idle;
  }
  if (terminal_) {
    return *terminal_;
  }
  if (packet_budget == 0) {
    return SdmaRingStatus::Runnable;
  }
  if (!valid_sdma_ring_config(config_)) {
    return latch(SdmaRingStatus::Malformed);
  }
  if (!access_) {
    if (pause_requested()) {
      return SdmaRingStatus::Runnable;
    }
    access_ = gpu_vm_->snapshot_pinned(config_.address_space, GpuVm::PinKind::SdmaPacket);
    if (!access_) {
      return latch(SdmaRingStatus::Faulted);
    }
  }

  const SdmaRingStatus initialized = initialize_cursor();
  if (initialized != SdmaRingStatus::Idle) {
    return initialized == SdmaRingStatus::Blocked ? initialized : latch(initialized);
  }

  if ((producer % sizeof(uint32_t)) != 0 || producer < cursor() ||
      producer - cursor() > config_.ring_bytes) {
    return latch(SdmaRingStatus::Malformed);
  }
  const std::size_t published_bytes = static_cast<std::size_t>(producer - cursor());
  if (!cursor_journal_.publication_pending() && packet_bytes_.size() > published_bytes) {
    return latch(SdmaRingStatus::Malformed);
  }

  if (cursor_journal_.publication_pending()) {
    const SdmaRingStatus published = publish_cursor();
    if (published != SdmaRingStatus::Idle) {
      return published == SdmaRingStatus::Blocked ? published
                                                  : latch(published, terminal_packet_header_);
    }
    const std::optional<SdmaRingStatus> terminal = terminal_after_publication_;
    if (terminal) {
      return latch(*terminal, terminal_packet_header_);
    }
    clear_packet();
    access_.reset();
    if (cursor() == producer) {
      return SdmaRingStatus::Idle;
    }
    if (pause_requested()) {
      return SdmaRingStatus::Runnable;
    }
    access_ = gpu_vm_->snapshot_pinned(config_.address_space, GpuVm::PinKind::SdmaPacket);
    if (!access_) {
      return latch(SdmaRingStatus::Faulted);
    }
  }

  std::size_t retired_packets = 0;
  for (;;) {
    if (stop_.stop_requested()) {
      return SdmaRingStatus::Idle;
    }
    if (cursor() == producer) {
      if (pending_conditional_bytes_) {
        return SdmaRingStatus::Blocked;
      }
      clear_packet();
      access_.reset();
      return SdmaRingStatus::Idle;
    }

    const std::size_t available_bytes = static_cast<std::size_t>(producer - cursor());
    SdmaPacketProcessResult result;
    if (pending_conditional_bytes_) {
      result.packet = {.status = PacketProcessStatus::Complete,
                       .retirement = PacketRetirement::Retire,
                       .retirement_bytes = pending_conditional_bytes_};
    } else if (continuation_.pending()) {
      result = packet_processor_.process(
          {.available_dwords = {}, .access = *access_, .continuation = continuation_});
      const PacketProcessResult &continued = result.packet_result();
      const std::size_t validation_bytes =
          continued.status == PacketProcessStatus::NeedInput ? 0 : available_bytes;
      if (!valid_packet_process_result(continued, validation_bytes, sizeof(uint32_t))) {
        return latch(SdmaRingStatus::Malformed);
      }
    } else {
      const SdmaRingStatus fetched =
          ensure_packet_bytes(producer, std::max(packet_bytes_.size(), sizeof(uint32_t)));
      if (fetched != SdmaRingStatus::Idle) {
        return fetched == SdmaRingStatus::Blocked ? fetched : latch(fetched);
      }

      for (;;) {
        // A ring fetch can span a posted disable. Never dispatch bytes
        // returned by that fetch after retirement has been requested.
        if (stop_.stop_requested()) {
          return SdmaRingStatus::Idle;
        }
        result = packet_processor_.process(
            {.available_dwords = packet_words_, .access = *access_, .continuation = continuation_});
        const PacketProcessResult &probe_result = result.packet_result();
        const std::size_t validation_bytes = probe_result.status == PacketProcessStatus::NeedInput
                                                 ? packet_bytes_.size()
                                                 : available_bytes;
        if (!valid_packet_process_result(probe_result, validation_bytes, sizeof(uint32_t))) {
          return latch(SdmaRingStatus::Malformed);
        }
        if (probe_result.status != PacketProcessStatus::NeedInput) {
          break;
        }
        const SdmaRingStatus expanded = ensure_packet_bytes(producer, probe_result.required_bytes);
        if (expanded != SdmaRingStatus::Idle) {
          return expanded == SdmaRingStatus::Blocked ? expanded : latch(expanded);
        }
      }
    }
    if (stop_.stop_requested()) {
      return SdmaRingStatus::Idle;
    }
    const PacketProcessResult &packet_result = result.packet_result();
    if (packet_result.status == PacketProcessStatus::NeedInput) {
      return latch(SdmaRingStatus::Malformed);
    }
    if (packet_result.status == PacketProcessStatus::Blocked) {
      return SdmaRingStatus::Blocked;
    }

    const SdmaRingStatus processing_status = map(packet_result.status);
    if (packet_result.retirement == PacketRetirement::Retire) {
      // COND_EXE can determine its skipped retirement extent from the header
      // alone. Preserve that completed decision, but do not advance beyond the
      // producer-visible ring extent. Retrying must not re-read the condition
      // after the producer publishes the skipped dwords.
      if (packet_result.retirement_bytes > config_.ring_bytes) {
        return latch(SdmaRingStatus::Malformed);
      }
      if (packet_result.retirement_bytes > available_bytes) {
        pending_conditional_bytes_ = packet_result.retirement_bytes;
        return SdmaRingStatus::Blocked;
      }
      const uint64_t retired_cursor = cursor() + packet_result.retirement_bytes;
      cursor_journal_.retire(retired_cursor, retired_cursor, *access_);
      if (processing_status != SdmaRingStatus::Idle) {
        terminal_after_publication_ = processing_status;
        terminal_packet_header_ = result.malformed_header;
      }
      const SdmaRingStatus published = publish_cursor();
      if (published != SdmaRingStatus::Idle) {
        return published == SdmaRingStatus::Blocked ? published
                                                    : latch(published, terminal_packet_header_);
      }
      const std::optional<SdmaRingStatus> terminal = terminal_after_publication_;
      if (terminal) {
        return latch(*terminal, terminal_packet_header_);
      }
      clear_packet();
      access_.reset();
      ++retired_packets;
    } else if (processing_status != SdmaRingStatus::Idle) {
      return latch(processing_status, result.malformed_header);
    } else {
      return latch(SdmaRingStatus::Malformed);
    }

    if (cursor() == producer) {
      return SdmaRingStatus::Idle;
    }
    if (retired_packets >= packet_budget || pause_requested()) {
      return SdmaRingStatus::Runnable;
    }
    access_ = gpu_vm_->snapshot_pinned(config_.address_space, GpuVm::PinKind::SdmaPacket);
    if (!access_) {
      return latch(SdmaRingStatus::Faulted);
    }
  }
}

QueuePreemptionState SdmaRingConsumer::preemption_state(bool terminal, bool direct) const {
  // KFD saves the device RPTR in its MQD; a fresh MQD starts at zero. An
  // evaluated COND_EXE has consumed its header even though memory writeback
  // waits for the entire skipped extent. A second preemption of the restored
  // suffix has no fetched header to count again.
  const std::size_t pending = publication_pending() ? 0 : pending_conditional_bytes_;
  const std::size_t consumed = direct && pending ? packet_bytes_.size() : 0;
  // After a first-command execution fault the device has consumed its root
  // bytes, even though the guest's memory RPTR still records zero retirement.
  const uint64_t saved_cursor =
      direct && terminal && cursor() == 0 ? faulted_first_packet_bytes_ : cursor() + consumed;
  return {.consumer_cursor =
              cursor_journal_.initialized() ? std::optional{saved_cursor} : std::nullopt,
          .terminal = terminal && (!direct || saved_cursor != 0),
          .pending_conditional_bytes = pending - consumed};
}

bool SdmaRingConsumer::in_flight() const {
  return access_.has_value() || !packet_bytes_.empty() || continuation_.pending() ||
         cursor_journal_.publication_pending();
}

bool SdmaRingConsumer::reconfigure(SdmaRingConfig config) {
  if (in_flight()) {
    return false;
  }
  config_ = std::move(config);
  ring_reader_ = CircularRingReader(config_.ring_base, config_.ring_bytes);
  cursor_journal_ = ConsumerCursorJournal(config_.read_pointer_address, config_.initial_cursor);
  reset();
  return true;
}

void SdmaRingConsumer::reset() {
  clear_in_flight();
  cursor_journal_.reset(config_.initial_cursor);
  pending_conditional_bytes_ = config_.pending_conditional_bytes;
  terminal_.reset();
  faulted_first_packet_bytes_ = 0;
}

void SdmaRingConsumer::cancel_in_flight() noexcept { clear_in_flight(); }

} // namespace rocjitsu::amdgpu
