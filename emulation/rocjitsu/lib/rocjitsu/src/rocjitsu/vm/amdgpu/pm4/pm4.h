// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/// @file
/// @brief PM4 packets, shader registers and submission lifetime state.

#include "rocjitsu/vm/amdgpu/pm4/pm4_data_transfer.h"
#include "util/diagnostic.h"
#include "util/result.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace rocjitsu::amdgpu {

/// @brief Compute register offsets relative to the SH register aperture.
inline constexpr uint32_t kPm4ComputeStartX = 0x204;
inline constexpr uint32_t kPm4ComputeNumThreadX = 0x207;
inline constexpr uint32_t kPm4ComputeNumThreadY = 0x208;
inline constexpr uint32_t kPm4ComputeNumThreadZ = 0x209;
inline constexpr uint32_t kPm4ComputePgmLo = 0x20c;
inline constexpr uint32_t kPm4ComputePgmHi = 0x20d;
inline constexpr uint32_t kPm4ComputeScratchLo = 0x210;
inline constexpr uint32_t kPm4ComputeScratchHi = 0x211;
inline constexpr uint32_t kPm4ComputePgmRsrc1 = 0x212;
inline constexpr uint32_t kPm4ComputePgmRsrc2 = 0x213;
inline constexpr uint32_t kPm4ComputePgmRsrc3Gfx10 = 0x228;
inline constexpr uint32_t kPm4ComputePgmRsrc3Gfx9 = 0x22d;
inline constexpr uint32_t kPm4ComputeTmpringSize = 0x218;
inline constexpr uint32_t kPm4ComputePgmRsrc3Gfx90a = kPm4ComputePgmRsrc3Gfx9;
inline constexpr uint32_t kPm4ComputeUserData0 = 0x240;

/// @brief Type-3 packet opcodes accepted by the command processor.
enum class Pm4Opcode : uint32_t {
  Nop = 0x10,
  SetBase = 0x11,
  ClearState = 0x12,
  SetPredication = 0x20,
  CondExec = 0x22,
  PredExec = 0x23,
  ContextControl = 0x28,
  PfpSyncMe = 0x42,
  SetContextReg = 0x69,
  SetContextRegPairs = 0xb8,
  SetContextRegPairsPacked = 0xb9,
  DispatchDirect = 0x15,
  DispatchIndirect = 0x16,
  DispatchDirectInterleaved = 0xa7,
  DispatchIndirectInterleaved = 0xa8,
  AtomicMem = 0x1e,
  WriteData = 0x37,
  WaitRegMem = 0x3c,
  IndirectBuffer = 0x3f,
  CopyData = 0x40,
  EventWrite = 0x46,
  StreamoutStatsQuery = 0xc3,
  ReleaseMem = 0x49,
  DmaData = 0x50,
  ContextRegRmw = 0x51,
  AcquireMem = 0x58,
  PrimeUtcl2 = 0x5d,
  LoadUconfigReg = 0x5e,
  LoadShReg = 0x5f,
  LoadContextReg = 0x61,
  LoadShRegIndex = 0x63,
  LoadContextRegIndex = 0x9f,
  InvalidateTlbs = 0x98,
  SetResources = 0xa0,
  SetShReg = 0x76,
  SetShRegIndex = 0x9b,
  SetUconfigReg = 0x79,
  SetUconfigRegIndex = 0x7a,
  SetShRegPairs = 0xba,
  SetUconfigRegPairs = 0xbe,
};

/// @brief Resident waves lease scratch slots independently of physical CU wave IDs.
/// @details A driver may size its scratch BO for a shader's occupancy, below the maximum
/// number of hardware wave slots. Retiring a wave makes its slot reusable.
class Pm4ScratchPool : public std::enable_shared_from_this<Pm4ScratchPool> {
public:
  explicit Pm4ScratchPool(uint32_t slots) {
    for (uint32_t i = slots; i; --i) {
      free_.push_back(i - 1);
    }
  }
  bool available(uint32_t count) {
    std::lock_guard lock(mutex_);
    return free_.size() >= count;
  }
  /// @brief Lease one slot until the last shared owner releases it.
  /// @details Exhaustion returns failure without changing existing leases.
  /// The pool must itself have shared ownership.
  /// @param emit_error Destination for failure diagnostics.
  util::FailureOr<std::shared_ptr<uint32_t>> acquire(util::DiagnosticEmitter emit_error = {}) {
    std::unique_ptr<uint32_t> slot;
    {
      std::unique_lock lock(mutex_);
      if (free_.empty()) {
        lock.unlock();
        return emit_error.emit() << "PM4 scratch pool exhausted";
      }
      slot = std::make_unique<uint32_t>();
      *slot = free_.back();
      free_.pop_back();
    }
    return std::shared_ptr<uint32_t>{slot.release(), [pool = shared_from_this()](uint32_t *slot) {
                                       std::lock_guard lock(pool->mutex_);
                                       pool->free_.push_back(*slot);
                                       delete slot;
                                     }};
  }

private:
  std::mutex mutex_;
  std::vector<uint32_t> free_;
};

/// @brief GPU address and remaining dword count of one indirect buffer.
struct Pm4IndirectBuffer {
  uint64_t address = 0;
  uint32_t dwords = 0;
  uint32_t depth = 0;
  /// Nonzero only for a root ring frame; nested IBs always use linear addresses.
  uint64_t ring_base = 0;
  uint32_t ring_bytes = 0;
  /// DRM asks the kernel to reset this ring's compute wave IDs before this IB.
  bool reset_gds_wave_id = false;
};

/// @brief Shared launch/wave failure status; wake the CP to cancel the owning queue.
struct Pm4FailureState {
  std::atomic<bool> failed{false};
  std::function<void()> wake;
  void fail() {
    failed.store(true, std::memory_order_release);
    if (wake) {
      wake();
    }
  }
};

/// @brief One PM4 stream and its return or frontend completion callback.
/// @details The CP evaluates dependencies without blocking its engine thread and
/// publishes completion only after all commands retire.
struct Pm4Submission {
  bool graphics_engine = false;
  bool allow_dispatch = true; ///< AQL vendor IBs disable this to reject shader launches.
  std::deque<Pm4IndirectBuffer> buffers;
  /// Admitted data packet; its owned effect must finish before another packet.
  std::optional<Pm4DataTransfer> data_transfer;
  uint32_t indirect_expansions = 0;
  static constexpr uint32_t kMaxIndirectDepth = 64;
  static constexpr uint32_t kMaxIndirectExpansions = 4096;
  std::shared_ptr<Pm4FailureState> failure = std::make_shared<Pm4FailureState>();
  /// @brief Check whether submission dependencies allow execution.
  /// @details Leave unset when there are no dependencies. Checked before each packet
  /// and before successful completion, including submissions without command buffers.
  /// Success with true allows progress; success with false returns for a later retry,
  /// leaving the submission queued and earlier packet effects intact. Before returning
  /// failure, the callback must emit its reason through the supplied DiagnosticEmitter.
  /// The processor logs that reason and invokes fault_queue; the CP then invokes each
  /// installed completion callback for every queued submission with false.
  std::function<util::FailureOr<bool>(util::DiagnosticEmitter)> ready;
  /// @brief Report submission retirement, failure, or cancellation.
  /// @details Called with true after successful retirement, including an empty stream,
  /// or false when the submission fails or is cancelled.
  std::function<void(bool)> complete;
};

/// Shader and graphics register state retained across a direct-ring preemption.
struct Pm4RegisterState {
  using ContextRegisters = std::array<uint32_t, 0x2000>;

  uint64_t indirect_base = 0;
  bool predicate_pass = true;
  std::array<uint32_t, 0x400> sh_registers{};
  ContextRegisters context_registers{};
  std::array<uint32_t, 0x4000> uconfig_registers{};
  /// One saved context bank; nested CLEAR_STATE pushes are unsupported.
  std::unique_ptr<ContextRegisters> saved_context_registers;
};

/// Owned by one direct HQD and accessed by CP under its queue lock. A parked
/// queue releases all command frames, backing transactions and VM leases.
struct Pm4RingCheckpoint {
  std::unique_ptr<Pm4RegisterState> registers;
  uint64_t consumer = 0;
  uint64_t producer = 0;
};

struct ComputeCommandState : Pm4RegisterState {
  std::deque<Pm4Submission> submissions;
};

} // namespace rocjitsu::amdgpu
