// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file sdma_packet_processor.h
/// @brief Transport-neutral AMD SDMA packet processing.

#pragma once

#include "rocjitsu/vm/amdgpu/device_cache_coherence.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"
#include "rocjitsu/vm/amdgpu/packet_processor.h"
#include "util/result.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>

namespace rocjitsu::amdgpu {

/// @brief Selects the SDMA packet layout and ordinary linear-copy count width.
/// @details LegacyExtendedCount retains the legacy layout but extends ordinary
/// linear-copy counts from 22 to 30 bits.
enum class SdmaPacketDialect {
  Legacy,
  LegacyExtendedCount,
  Gfx11Plus,
  Gfx1250,
  /// RDNA4 keeps the gfx11 packet sizes. COPY_LINEAR_RECT uses the GFX12 placement.
  Rdna4,
};

using SdmaCacheOperation = DeviceCacheOperation;
using SdmaCacheLease = DeviceCacheMaintenanceLease;
using SdmaMemoryIngressHandler =
    std::function<MemoryIngressAdmission(const GpuVmAccess &, std::span<const MemoryIngressSpan>)>;

/// @brief Queue-owned semantic state for one partially executed SDMA packet.
/// @details The ring consumer owns this object alongside its immutable VM
/// snapshot. Only SdmaPacketProcessor interprets or mutates the opaque state.
class SdmaPacketContinuation {
public:
  SdmaPacketContinuation();
  ~SdmaPacketContinuation();

  SdmaPacketContinuation(const SdmaPacketContinuation &) = delete;
  SdmaPacketContinuation &operator=(const SdmaPacketContinuation &) = delete;
  SdmaPacketContinuation(SdmaPacketContinuation &&) noexcept;
  SdmaPacketContinuation &operator=(SdmaPacketContinuation &&) noexcept;

  [[nodiscard]] bool pending() const noexcept;
  /// Whether the current, unfinished operation has already made a visible change.
  [[nodiscard]] bool has_partial_effects() const noexcept;

  class Impl;

private:
  std::unique_ptr<Impl> impl_;
  friend class SdmaPacketProcessor;
};

/// @brief Typed input for starting or continuing one SDMA root-ring packet.
struct SdmaPacketProcessRequest {
  std::span<const uint32_t> available_dwords;
  const GpuVmAccess &access;
  SdmaPacketContinuation &continuation;
};

/// @brief Common packet disposition plus SDMA-specific progress diagnostics.
struct SdmaPacketProcessResult {
  [[nodiscard]] const PacketProcessResult &packet_result() const noexcept { return packet; }

  PacketProcessResult packet;
  bool operation_committed = false;
  bool completion_published = false;
  /// @brief Offending root or indirect packet header, if available, for a malformed result.
  std::optional<uint32_t> malformed_header = std::nullopt;
};

/// @brief Result of reading one frontend register for an SDMA poll packet.
struct SdmaPacketRegisterReadResult {
  VmAccessOutcome outcome = VmAccessOutcome::Faulted;
  uint32_t value = 0;
};

/// @brief Narrow environment hooks for operations outside the GPU virtual address space.
/// @details Report expected failures and maintenance retries through returned outcomes.
class SdmaPacketCallbacks {
public:
  /// Non-Complete must mean that no externally visible callback effect occurred.
  /// The processor may invoke the callback again after a blocked attempt.
  /// Read a register value without interpreting the poll comparison function.
  /// An absent callback lets a functional adapter accept register polls without
  /// fabricating register state; transport adapters provide raw reads and the
  /// processor applies the packet's mask and comparison exactly once.
  std::function<SdmaPacketRegisterReadResult(uint32_t address)> read_register;
  std::function<VmAccessOutcome(uint32_t address, uint32_t value)> write_register;
  std::function<VmAccessOutcome(uint32_t data)> deliver_interrupt;
  /// The returned lease spans every direct memory effect. It is released when
  /// execution yields and reacquired before the effect resumes.
  /// CacheMaintenanceOutcome::Retry preserves the continuation for retry without
  /// a protected effect. A returned failure is terminal: a packet with an already
  /// committed prefix retires; otherwise retirement is held before the effect.
  /// Either terminal disposition clears the continuation.
  std::function<util::FailureOr<CacheMaintenanceResult>(SdmaCacheOperation operation)>
      acquire_cache_maintenance;
  std::function<uint64_t()> timestamp;
  /// Admit each data or atomic memory step before local cache/backing effects.
  /// A closed gate returns Unavailable without consuming packet progress.
  SdmaMemoryIngressHandler admit_memory_ingress;
  /// Optional KFD authority for a private UC GTT COPY source. Only the COPY
  /// source read consumes this hook; other packets keep caller maintenance.
  std::function<VmPrivateUcGttCopySourceAdmission(const GpuVmAccess &, uint64_t, std::size_t)>
      admit_private_uc_gtt_copy_source;
  /// Optional notification that a packet decremented a completion signal: the
  /// signal of a copy or swap, or a negative atomic add, which counts as a
  /// completion signal only when deliver_interrupt is set. Runs once per
  /// decrement, after the value and any event interrupt are published,
  /// including for signals without an event id, which raise no interrupt. It
  /// must not fail or re-enter the processor.
  std::function<void()> signal_completed;
  /// A retiring frontend can stop new packets and autonomous retries
  /// before it is safe to wait for the worker to detach.
  std::stop_token ring_stop{};
};

/// @brief Processes the union of SDMA packets used by legacy and PCI queues.
/// @details The processor owns protocol interpretation and environment callbacks,
/// while its caller owns the semantic continuation and immutable VM snapshot.
/// Supplying a pending continuation resumes the packet without replaying effects.
class SdmaPacketProcessor {
public:
  using Request = SdmaPacketProcessRequest;
  using Result = SdmaPacketProcessResult;

  static constexpr std::size_t kMaxIndirectDepth = 4;

  explicit SdmaPacketProcessor(SdmaPacketDialect dialect, SdmaPacketCallbacks callbacks = {});
  ~SdmaPacketProcessor();

  SdmaPacketProcessor(const SdmaPacketProcessor &) = delete;
  SdmaPacketProcessor &operator=(const SdmaPacketProcessor &) = delete;
  SdmaPacketProcessor(SdmaPacketProcessor &&) noexcept;
  SdmaPacketProcessor &operator=(SdmaPacketProcessor &&) noexcept;

  /// Inspect, begin, or continue only the first packet in @p request.
  /// @details NeedInput reports the bounded prefix required to determine or
  /// execute a fresh packet. Any later packets in the span are never retained.
  [[nodiscard]] Result process(Request request);
  /// Cancel retained packet, IB, and exact-once progress state.
  /// Already committed external effects are not rolled back.
  void reset(SdmaPacketContinuation &continuation) noexcept;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

static_assert(PacketProcessor<SdmaPacketProcessor>);

} // namespace rocjitsu::amdgpu
