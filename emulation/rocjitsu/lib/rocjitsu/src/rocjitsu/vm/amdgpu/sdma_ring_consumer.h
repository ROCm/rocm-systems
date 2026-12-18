// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file sdma_ring_consumer.h
/// @brief Transport-neutral SDMA root-ring execution.

#pragma once

#include "rocjitsu/vm/amdgpu/circular_ring_reader.h"
#include "rocjitsu/vm/amdgpu/consumer_cursor_journal.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"
#include "rocjitsu/vm/amdgpu/sdma_packet_processor.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stop_token>
#include <vector>

namespace rocjitsu::amdgpu {

struct QueuePreemptionState;

enum class SdmaRingStatus : uint8_t {
  Idle,
  Runnable,
  Blocked,
  Faulted,
  Malformed,
};

/// @brief Configuration whose lifetime is owned by one SDMA queue.
class SdmaRingConfig {
public:
  AddressSpaceHandle address_space;
  uint64_t ring_base = 0;
  uint64_t ring_bytes = 0;
  uint64_t read_pointer_address = 0;
  /// Device-side cursor supplied by an MQD or register file. When absent, the
  /// processor acquires the initial cursor from read_pointer_address.
  std::optional<uint64_t> initial_cursor = std::nullopt;
  /// Evaluated COND_EXE retirement extent at the saved initial cursor.
  std::size_t pending_conditional_bytes = 0;

  friend bool operator==(const SdmaRingConfig &, const SdmaRingConfig &) = default;
};

/// @brief Whether a queue layout can be admitted without a terminal service failure.
[[nodiscard]] bool valid_sdma_ring_config(const SdmaRingConfig &config);

/// @brief Executes one SDMA root ring independently of its doorbell transport.
/// @details Each root packet captures one immutable GpuVmAccess and retains it
/// through bounded ring fetch, packet execution, and cursor publication.
/// Blocked work is resumed without replaying completed fetch segments or packet
/// effects.
class SdmaRingConsumer {
public:
  using Config = SdmaRingConfig;
  using Status = SdmaRingStatus;

  SdmaRingConsumer(GpuVm &gpu_vm, Config config, SdmaPacketProcessor packet_processor);
  SdmaRingConsumer(GpuVm &gpu_vm, Config config, SdmaPacketDialect dialect,
                   SdmaPacketCallbacks callbacks = {});
  ~SdmaRingConsumer();

  SdmaRingConsumer(const SdmaRingConsumer &) = delete;
  SdmaRingConsumer &operator=(const SdmaRingConsumer &) = delete;
  SdmaRingConsumer(SdmaRingConsumer &&) noexcept;
  SdmaRingConsumer &operator=(SdmaRingConsumer &&) noexcept = delete;

  /// @brief Run packets through @p producer, an absolute byte cursor.
  /// @details At most @p packet_budget root-ring packets are retired in one
  /// call. Runnable reports that runnable work remains and lets the owning scheduler
  /// service another queue before resuming this one.
  [[nodiscard]] Status service(uint64_t producer,
                               std::size_t packet_budget = std::numeric_limits<std::size_t>::max(),
                               const std::atomic<bool> *pause_at_boundary = nullptr);

  /// @brief Replace the queue layout when no operation is in flight.
  [[nodiscard]] bool reconfigure(Config config);
  /// @brief Discard retry and terminal state while preserving the configuration.
  void reset();
  /// @brief Cancel deferred packet work when its queue is force-closed.
  void cancel_in_flight() noexcept;

  [[nodiscard]] bool in_flight() const;
  /// Permanent destruction can discard a saved COND_EXE decision and finished
  /// indirect children. Only a partially committed operation or cursor must drain.
  [[nodiscard]] bool can_destroy() const {
    return !continuation_.has_partial_effects() && !publication_pending();
  }
  /// A direct scheduler can resume a root poll or a saved conditional
  /// retirement. No pending owner request or writeback may be lost.
  [[nodiscard]] bool restartable_wait() const {
    return !publication_pending() &&
           (pending_conditional_bytes_ || continuation_.waiting_on_root_poll());
  }
  /// @brief Capture the quiescent ring state for the next binding.
  [[nodiscard]] QueuePreemptionState preemption_state(bool terminal, bool direct) const;
  [[nodiscard]] bool publication_pending() const { return cursor_journal_.publication_pending(); }
  [[nodiscard]] uint64_t cursor() const { return cursor_journal_.cursor(); }
  [[nodiscard]] std::optional<Status> terminal() const { return terminal_; }
  [[nodiscard]] const Config &config() const { return config_; }

private:
  [[nodiscard]] SdmaRingStatus initialize_cursor();
  [[nodiscard]] SdmaRingStatus ensure_packet_bytes(uint64_t producer, std::size_t required_bytes);
  [[nodiscard]] SdmaRingStatus publish_cursor();
  [[nodiscard]] SdmaRingStatus latch(SdmaRingStatus outcome,
                                     std::optional<uint32_t> malformed_header = std::nullopt);
  [[nodiscard]] MemoryIngressAdmission admit_control(uint64_t address, std::size_t size,
                                                     VmAccessKind access) const;
  void clear_packet();
  void clear_in_flight();

  GpuVm *gpu_vm_ = nullptr;
  SdmaRingConfig config_;
  CircularRingReader ring_reader_;
  ConsumerCursorJournal cursor_journal_;
  SdmaMemoryIngressHandler ingress_handler_;
  std::stop_token stop_;
  SdmaPacketProcessor packet_processor_;
  SdmaPacketContinuation continuation_;
  std::optional<GpuVmAccess> access_;
  std::vector<std::byte> packet_bytes_;
  CircularRingReadProgress packet_fetch_progress_;
  std::vector<uint32_t> packet_words_;
  uint64_t packet_start_cursor_ = 0;
  std::size_t pending_conditional_bytes_ = 0;
  std::optional<SdmaRingStatus> terminal_after_publication_;
  std::optional<uint32_t> terminal_packet_header_;
  std::optional<SdmaRingStatus> terminal_;
  std::size_t faulted_first_packet_bytes_ = 0;
};

} // namespace rocjitsu::amdgpu
