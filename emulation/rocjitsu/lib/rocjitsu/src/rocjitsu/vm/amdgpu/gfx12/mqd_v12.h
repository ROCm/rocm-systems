// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/gfx12/sdma_ring.h"
#include "rocjitsu/vm/amdgpu/mes/mes_protocol.h"

#include <array>
#include <cstdint>
#include <span>

namespace rocjitsu::amdgpu {

inline constexpr uint32_t kV12HqdStart = 130;
// CP_HQD_ERROR, relative to CP_HQD_ACTIVE. AQL_ERROR marks an AQL queue that cannot be resumed.
inline constexpr uint32_t kV12HqdError = 49;
inline constexpr uint32_t kV12HqdAqlError = 1u << 5;

// The v12 compute and v12.1 compute/MES descriptors share this HQD window.
[[nodiscard]] inline VmAccessOutcome read_v12_compute_mqd(const GpuVmAccess &access,
                                                          uint64_t address, ComputeMqd &mqd) {
  constexpr uint32_t kHqdStart = kV12HqdStart * sizeof(uint32_t);
  constexpr uint32_t kNoUpdateReadPointer = 1u << 27;
  std::array<uint32_t, kHqdAqlControl + 1> hqd_words{};
  if (address == 0 || address > UINT64_MAX - kHqdStart) {
    return VmAccessOutcome::Malformed;
  }
  const VmAccessOutcome outcome =
      access.read(address + kHqdStart, std::as_writable_bytes(std::span(hqd_words)));
  if (outcome != VmAccessOutcome::Complete) {
    return outcome;
  }
  mqd.hqd = decode_compute_hqd([&](uint32_t reg) { return hqd_words[reg]; });
  mqd.aql = (hqd_words[kHqdControl] & kNoUpdateReadPointer) != 0 || hqd_words[kHqdAqlControl] != 0;
  mqd.error = hqd_words[kV12HqdError];
  return mqd.hqd.ring_dwords != 0 ? VmAccessOutcome::Complete : VmAccessOutcome::Malformed;
}

// Both KFD v12 MQD managers use v12_sdma_mqd. Save and restore use the
// same cursor and context-switch status fields as the admission read.
inline constexpr uint32_t kV12SdmaCursor = SdmaRingLayout::kRead;
inline constexpr uint32_t kV12SdmaContextSwitchStatus = 30;
inline constexpr uint32_t kV12SdmaQueueHangException = 1u << 5;

[[nodiscard]] inline VmAccessOutcome read_v12_sdma_mqd(const GpuVmAccess &access, uint64_t address,
                                                       SdmaMqd &mqd) {
  constexpr uint32_t kWritePointerAddress = 24;
  constexpr uint32_t kDriverEngineId = 126;
  std::array<uint32_t, 128> words{};
  if (address == 0) {
    return VmAccessOutcome::Malformed;
  }
  const VmAccessOutcome outcome = access.read(address, std::as_writable_bytes(std::span(words)));
  if (outcome != VmAccessOutcome::Complete) {
    return outcome;
  }
  const auto field = [&](uint32_t reg) { return words[reg]; };
  mqd = {.ring = decode_sdma_ring(kSdmaV7Ring, field),
         .write_pointer_address = read_queue_pair(field, kWritePointerAddress),
         .engine_id = words[kDriverEngineId],
         .context_switch_status = words[kV12SdmaContextSwitchStatus]};
  return mqd.ring.size_bytes != 0 ? VmAccessOutcome::Complete : VmAccessOutcome::Malformed;
}

} // namespace rocjitsu::amdgpu
